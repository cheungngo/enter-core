"""Colab / Drive cache configuration and ledger orchestration (shared from cgr_enter)."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

from enter_core.claims.decorators import claim
from enter_core.governance.ledger import (
    CacheStatus,
    GovernanceLedger,
    load_governance_config,
    verify_from_config,
)
from enter_core.types.result import Provenance, Result


@dataclass(frozen=True, slots=True)
class ConfigAuditOut:
    ok: bool
    n_entries: int
    n_pinned_match: int
    n_unpinned: int
    n_mismatch: int
    n_missing: int
    n_failures: int
    strict: bool


def load_cache_config(config_path: str | Path) -> dict[str, Any]:
    """Load a Colab/Drive governance cache config (YAML or JSON) via enter_core.governance."""
    cfg, _sha = load_governance_config(config_path)
    return cfg


def build_ledger_from_config(
    config_path: str | Path,
    *,
    data_root: str | Path | None = None,
    lock_path: str | Path | None = None,
    strict: bool = True,
) -> GovernanceLedger:
    """Build a fail-closed GovernanceLedger from a Colab/Drive config file."""
    cfg, _sha = load_governance_config(config_path)
    root = Path(data_root) if data_root is not None else Path(cfg.get("root") or Path(config_path).resolve().parent)
    ledger, _lock, _failures = verify_from_config(config_path, data_root=root, lock_path=lock_path, strict=strict)
    return ledger


@claim("GOVERNANCE.COLAB_COMPAT")
def run_config_audit(
    config_path: str | Path,
    *,
    data_root: str | Path | None = None,
    lock_path: str | Path | None = None,
    strict: bool = True,
) -> Result[ConfigAuditOut]:
    """Build and verify a fail-closed cache ledger from a Colab/Drive config file."""
    cfg, _sha = load_governance_config(config_path)
    root = Path(data_root) if data_root is not None else Path(cfg.get("root") or Path(config_path).resolve().parent)
    ledger, _lock, failures = verify_from_config(config_path, data_root=root, lock_path=lock_path, strict=strict)
    entries = list(ledger.entries.values())
    n_match = sum(1 for e in entries if e.status is CacheStatus.PINNED_MATCH)
    n_unp = sum(1 for e in entries if e.status is CacheStatus.UNPINNED)
    n_mis = sum(1 for e in entries if e.status is CacheStatus.DIGEST_MISMATCH)
    n_miss = sum(1 for e in entries if e.status is CacheStatus.MISSING_FILE)

    entry = run_config_audit.__enter_claim__  # type: ignore[attr-defined]
    return Result(
        value=ConfigAuditOut(
            ok=len(failures) == 0,
            n_entries=len(entries),
            n_pinned_match=n_match,
            n_unpinned=n_unp,
            n_mismatch=n_mis,
            n_missing=n_miss,
            n_failures=len(failures),
            strict=strict,
        ),
        flags=(),
        provenance=Provenance(
            claim_id=entry.id,
            function="enter_core.governance.colab_compat.run_config_audit",
            params={"strict": strict, "n_entries": len(entries)},
            rubric=entry.to_rubric(),
        ),
        schema="enter_core/colab_audit@1",
    )
