"""Fail-closed governance ledger, strict verification, and Oai272/A bit-gap deviation accounting (ADR-007)."""

from __future__ import annotations

import hashlib
import json
import subprocess
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import Any, Mapping

from enter_core._version import __version__
from enter_core.governance.atomic import atomic_write_text
from enter_core.governance.live_checks import run_live_check
from enter_core.governance.lockfile import Lockfile, load_lockfile
from enter_core.governance.merkle import merkle_sha256_directory, sha256_file
from enter_core.governance.paths import resolve_confined
from enter_core.governance.strict_json import dumps_strict


class CacheStatus(str, Enum):
    PINNED_MATCH = "PINNED_MATCH"
    PENDING_EXTERNAL = "PENDING_EXTERNAL"
    UNPINNED = "UNPINNED"
    DIGEST_MISMATCH = "DIGEST_MISMATCH"
    MISSING_FILE = "MISSING_FILE"
    UNLISTED_FILES = "UNLISTED_FILES"
    LIVE_CHECK_FAILED = "LIVE_CHECK_FAILED"
    PATH_ESCAPE = "PATH_ESCAPE"


@dataclass(frozen=True, slots=True)
class LedgerEntry:
    name: str
    rel_path: str
    kind: str
    status: CacheStatus
    sha256: str | None
    expected_sha256: str | None
    detail: str = ""


@dataclass(frozen=True, slots=True)
class Failure:
    name: str
    reason: str
    detail: str = ""


@dataclass(frozen=True, slots=True)
class DeviationRecord:
    """Oai272/A conditional bit-gap accounting record."""

    code: str
    detail: str
    bit_gap: float = 0.0


def _code_repo_git_commit() -> str | None:
    """Read git commit from the enter_core code repository (never the data root)."""
    repo_dir = Path(__file__).resolve().parents[3]
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            cwd=str(repo_dir),
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=3,
        ).strip()
        return out or None
    except Exception:
        return None


def strict_failures(ledger: GovernanceLedger, lock: Lockfile | None) -> list[Failure]:
    """ADR-007 fail-closed verification rule.

    Only PINNED_MATCH, or PENDING_EXTERNAL for a cache never pinned in lock, passes.
    Missing lock, unknown check, removed entry, unlisted file, or config drift all fail.
    """
    if lock is None:
        return [Failure("<lockfile>", "MISSING_LOCKFILE", "Strict mode requires an existing lockfile.")]
    out: list[Failure] = []
    for name, e in sorted(ledger.entries.items()):
        if e.status is CacheStatus.PINNED_MATCH:
            continue
        if e.status is CacheStatus.PENDING_EXTERNAL and name not in lock.digests:
            continue
        out.append(Failure(name, e.status.value, e.detail))

    for missing_name in sorted(set(lock.digests.keys()) - set(ledger.entries.keys())):
        out.append(Failure(missing_name, "IN_LOCK_NOT_IN_CONFIG", "Pinned entry removed from config."))

    if lock.config_sha256 != ledger.config_sha256:
        out.append(
            Failure(
                "<config>",
                "CONFIG_DRIFT",
                f"lock={lock.config_sha256} != ledger={ledger.config_sha256}",
            )
        )
    return out


class GovernanceLedger:
    """Audited cache ledger with strict fail-closed hashing and Oai272/A bit-gap tracking."""

    def __init__(
        self,
        *,
        study_id: str,
        data_root: str | Path,
        config_sha256: str,
        strict: bool = True,
        sidecar_path: str | Path | None = None,
    ) -> None:
        self.study_id = study_id
        self.data_root = Path(data_root).resolve(strict=False)
        self.config_sha256 = config_sha256
        self.strict = strict
        self.sidecar_path = Path(sidecar_path) if sidecar_path is not None else None
        self.entries: dict[str, LedgerEntry] = {}
        self.deviations: list[DeviationRecord] = []
        self.git_commit = _code_repo_git_commit()
        self._sidecar_cache: dict[str, dict[str, Any]] = {}
        if not self.strict and self.sidecar_path and self.sidecar_path.is_file():
            try:
                self._sidecar_cache = json.loads(self.sidecar_path.read_text(encoding="utf-8"))
            except Exception:
                self._sidecar_cache = {}

    def _hash_file(self, resolved: Path, rel_path: str) -> str:
        # Sidecar cache is strictly disabled when strict=True
        if not self.strict:
            st = resolved.stat()
            cached = self._sidecar_cache.get(rel_path)
            if (
                cached is not None
                and cached.get("size") == st.st_size
                and cached.get("mtime_ns") == st.st_mtime_ns
                and isinstance(cached.get("sha256"), str)
            ):
                return str(cached["sha256"])
        return sha256_file(resolved)

    def register_entry(
        self,
        name: str,
        *,
        rel_path: str,
        kind: str = "file",
        expected_external: bool = False,
        expected_sha256: str | None = None,
        declared_files: list[str] | None = None,
        live_check: str | None = None,
    ) -> LedgerEntry:
        """Hash and verify a single cache file or directory under confined data_root."""
        try:
            resolved = resolve_confined(self.data_root, rel_path)
        except Exception as exc:
            entry = LedgerEntry(
                name=name,
                rel_path=rel_path,
                kind=kind,
                status=CacheStatus.PATH_ESCAPE,
                sha256=None,
                expected_sha256=expected_sha256,
                detail=str(exc),
            )
            self.entries[name] = entry
            return entry

        if not resolved.exists():
            status = CacheStatus.PENDING_EXTERNAL if expected_external else CacheStatus.MISSING_FILE
            entry = LedgerEntry(
                name=name,
                rel_path=rel_path,
                kind=kind,
                status=status,
                sha256=None,
                expected_sha256=expected_sha256,
                detail="Not present on disk",
            )
            self.entries[name] = entry
            return entry

        if kind == "directory":
            rep = merkle_sha256_directory(resolved, declared_rel_files=declared_files)
            if rep.unlisted_files:
                entry = LedgerEntry(
                    name=name,
                    rel_path=rel_path,
                    kind=kind,
                    status=CacheStatus.UNLISTED_FILES,
                    sha256=rep.merkle_sha256,
                    expected_sha256=expected_sha256,
                    detail=f"Unlisted files: {list(rep.unlisted_files)}",
                )
                self.entries[name] = entry
                return entry
            if rep.missing_declared_files:
                entry = LedgerEntry(
                    name=name,
                    rel_path=rel_path,
                    kind=kind,
                    status=CacheStatus.MISSING_FILE,
                    sha256=rep.merkle_sha256,
                    expected_sha256=expected_sha256,
                    detail=f"Missing declared files: {list(rep.missing_declared_files)}",
                )
                self.entries[name] = entry
                return entry
            digest = rep.merkle_sha256
        else:
            digest = self._hash_file(resolved, rel_path)

        if live_check is not None:
            chk = run_live_check(live_check, resolved)
            if not chk.passed:
                entry = LedgerEntry(
                    name=name,
                    rel_path=rel_path,
                    kind=kind,
                    status=CacheStatus.LIVE_CHECK_FAILED,
                    sha256=digest,
                    expected_sha256=expected_sha256,
                    detail=f"{chk.status}: {chk.detail}",
                )
                self.entries[name] = entry
                return entry

        if expected_sha256 is None:
            status = CacheStatus.UNPINNED
            detail = "No pinned digest in lockfile."
        elif digest == expected_sha256:
            status = CacheStatus.PINNED_MATCH
            detail = "Digest matches lockfile."
        else:
            status = CacheStatus.DIGEST_MISMATCH
            detail = f"actual={digest} != expected={expected_sha256}"

        entry = LedgerEntry(
            name=name,
            rel_path=rel_path,
            kind=kind,
            status=status,
            sha256=digest,
            expected_sha256=expected_sha256,
            detail=detail,
        )
        self.entries[name] = entry
        return entry

    def log_deviation(self, code: str, detail: str, *, bit_gap: float = 0.0) -> None:
        if bit_gap < 0.0:
            raise ValueError("bit_gap must be >= 0.0")
        self.deviations.append(DeviationRecord(code=code, detail=detail, bit_gap=float(bit_gap)))

    @property
    def total_bit_gap(self) -> float:
        return sum(d.bit_gap for d in self.deviations)

    def current_digests(self) -> dict[str, str]:
        return {k: e.sha256 for k, e in sorted(self.entries.items()) if e.sha256 is not None}

    def write_artifacts(self, out_dir: str | Path) -> tuple[Path, Path]:
        """Atomically write ledger.json and DEVIATIONS.md."""
        out = Path(out_dir)
        out.mkdir(parents=True, exist_ok=True)
        payload = {
            "schema": "enter_core/governance_ledger@1",
            "study_id": self.study_id,
            "enter_core_version": __version__,
            "git_commit": self.git_commit,
            "config_sha256": self.config_sha256,
            "strict": self.strict,
            "total_bit_gap": self.total_bit_gap,
            "entries": {k: v for k, v in sorted(self.entries.items())},
            "deviations": self.deviations,
        }
        ledger_path = atomic_write_text(out / "ledger.json", dumps_strict(payload) + "\n")
        dev_lines = [
            f"# Deviations — {self.study_id}",
            "",
            f"- Total conditional bit-gap (Oai272/A): `{self.total_bit_gap:.4f}`",
            "",
        ]
        if not self.deviations:
            dev_lines.append("No deviations recorded.")
        else:
            for d in self.deviations:
                dev_lines.append(f"- **{d.code}** (bit_gap={d.bit_gap:.4f}): {d.detail}")
        dev_path = atomic_write_text(out / "DEVIATIONS.md", "\n".join(dev_lines) + "\n")
        return ledger_path, dev_path


def load_governance_config(config_path: str | Path) -> tuple[dict[str, Any], str]:
    """Load JSON or YAML cache config and return (parsed_dict, sha256_of_raw_bytes)."""
    p = Path(config_path)
    raw = p.read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    text = raw.decode("utf-8")
    if p.suffix.lower() == ".json":
        data = json.loads(text)
    else:
        try:
            import yaml  # type: ignore[import-untyped]

            data = yaml.safe_load(text)
        except ImportError as exc:
            raise ImportError("YAML config requires `enter-core[governance]` (pyyaml).") from exc
    if not isinstance(data, dict):
        raise ValueError("Governance config must be a mapping.")
    return data, digest


def verify_from_config(
    config_path: str | Path,
    *,
    data_root: str | Path,
    lock_path: str | Path | None = None,
    strict: bool = True,
) -> tuple[GovernanceLedger, Lockfile | None, list[Failure]]:
    """Build ledger from config, load lockfile if present, and compute strict_failures."""
    cfg, cfg_sha = load_governance_config(config_path)
    study_id = str(cfg.get("study_id", "ENTER_STUDY"))  # enter-lint-allow
    sidecar = cfg.get("sidecar_cache")
    sidecar_p = (Path(data_root) / sidecar) if (sidecar and not strict) else None

    lf: Lockfile | None = None
    if lock_path is not None and Path(lock_path).is_file():
        lf = load_lockfile(lock_path)

    ledger = GovernanceLedger(
        study_id=study_id,
        data_root=data_root,
        config_sha256=cfg_sha,
        strict=strict,
        sidecar_path=sidecar_p,
    )
    caches = cfg.get("caches", {})
    if not isinstance(caches, Mapping):
        raise ValueError("Config `caches` section must be a mapping.")

    for name, spec in sorted(caches.items()):
        exp_sha = lf.digests.get(name) if lf is not None else None
        ledger.register_entry(
            str(name),
            rel_path=str(spec["path"]),
            kind=str(spec.get("kind", "file")),  # enter-lint-allow
            expected_external=bool(spec.get("expected_external", False)),  # enter-lint-allow
            expected_sha256=exp_sha,
            declared_files=spec.get("declared_files"),
            live_check=spec.get("live_check"),
        )

    failures = strict_failures(ledger, lf) if strict else []
    return ledger, lf, failures
