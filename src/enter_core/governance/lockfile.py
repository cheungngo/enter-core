"""Lockfile management: pin with --force + timestamped archive, self-digest, config digest."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping

from enter_core._version import __version__
from enter_core.governance.atomic import atomic_write_text
from enter_core.governance.strict_json import dumps_strict


class LockfileError(RuntimeError):
    """Raised on lockfile overwrite refusal, corruption, or digest mismatch."""


@dataclass(frozen=True, slots=True)
class Lockfile:
    digests: dict[str, str]
    config_sha256: str
    enter_core_version: str
    created_utc: str
    self_sha256: str
    replaced_digests: dict[str, dict[str, str]] = ()  # type: ignore[assignment]

    def __post_init__(self) -> None:
        if not isinstance(self.replaced_digests, dict):
            object.__setattr__(self, "replaced_digests", dict(self.replaced_digests))


def _compute_lock_body_digest(body: Mapping[str, Any]) -> str:
    raw = dumps_strict(body, indent=None, sort_keys=True).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def pin_lockfile(
    lock_path: str | Path,
    *,
    digests: Mapping[str, str],
    config_sha256: str,
    force: bool = False,
) -> tuple[Lockfile, Path | None]:
    """Write a lockfile; refuses overwrite without force=True and archives old lock."""
    target = Path(lock_path)
    archive_path: Path | None = None
    replaced: dict[str, dict[str, str]] = {}

    if target.exists():
        if not force:
            raise LockfileError(
                f"Lockfile {target} already exists; refusing to overwrite without --force."
            )
        old_text = target.read_text(encoding="utf-8")
        ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        archive_path = target.with_name(f"lock.{ts}.json")
        atomic_write_text(archive_path, old_text)
        try:
            old_data = json.loads(old_text)
            old_digests = old_data.get("digests", {})
            for k, new_d in digests.items():
                old_d = old_digests.get(k)
                if old_d is not None and old_d != new_d:
                    replaced[k] = {"old": str(old_d), "new": str(new_d)}
        except Exception:
            pass

    created = datetime.now(timezone.utc).isoformat()
    body = {
        "digests": {str(k): str(v) for k, v in sorted(digests.items())},
        "config_sha256": str(config_sha256),
        "enter_core_version": __version__,
        "created_utc": created,
        "replaced_digests": replaced,
    }
    self_digest = _compute_lock_body_digest(body)
    payload = dict(body)
    payload["self_sha256"] = self_digest
    atomic_write_text(target, dumps_strict(payload) + "\n")

    lf = Lockfile(
        digests=dict(body["digests"]),  # type: ignore[arg-type]
        config_sha256=str(config_sha256),
        enter_core_version=__version__,
        created_utc=created,
        self_sha256=self_digest,
        replaced_digests=replaced,
    )
    return lf, archive_path


def load_lockfile(lock_path: str | Path) -> Lockfile:
    """Load and verify the self-digest of a lockfile."""
    p = Path(lock_path)
    if not p.is_file():
        raise LockfileError(f"Lockfile not found: {p}")
    data = json.loads(p.read_text(encoding="utf-8"))
    if not isinstance(data, dict) or "digests" not in data or "self_sha256" not in data:
        raise LockfileError(f"Malformed lockfile: {p}")
    recorded = str(data["self_sha256"])
    body = {k: v for k, v in data.items() if k != "self_sha256"}
    expected = _compute_lock_body_digest(body)
    if recorded != expected:
        raise LockfileError(f"Lockfile self-digest mismatch in {p}: {recorded} != {expected}")
    return Lockfile(
        digests={str(k): str(v) for k, v in data["digests"].items()},
        config_sha256=str(data["config_sha256"]),
        enter_core_version=str(data["enter_core_version"]),
        created_utc=str(data["created_utc"]),
        self_sha256=recorded,
        replaced_digests=dict(data.get("replaced_digests", {})),
    )
