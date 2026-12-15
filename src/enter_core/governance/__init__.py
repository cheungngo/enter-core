"""Layer 4 fail-closed governance, lockfiles, Merkle hashing, and strict JSON."""

from enter_core.governance.atomic import atomic_write_bytes, atomic_write_text
from enter_core.governance.ledger import (
    CacheStatus,
    DeviationRecord,
    Failure,
    GovernanceLedger,
    LedgerEntry,
    load_governance_config,
    strict_failures,
    verify_from_config,
)
from enter_core.governance.live_checks import LIVE_CHECK_REGISTRY, LiveCheckResult, run_live_check
from enter_core.governance.lockfile import Lockfile, LockfileError, load_lockfile, pin_lockfile
from enter_core.governance.merkle import MerkleDirectoryReport, merkle_sha256_directory, sha256_file
from enter_core.governance.paths import PathEscapeError, bounded_glob, resolve_confined
from enter_core.governance.strict_json import dumps_strict

from enter_core.governance.colab_compat import ConfigAuditOut, build_ledger_from_config, load_cache_config, run_config_audit

__all__ = [
    "run_config_audit",
    "load_cache_config",
    "build_ledger_from_config",
    "ConfigAuditOut",
    "CacheStatus",
    "DeviationRecord",
    "Failure",
    "GovernanceLedger",
    "LIVE_CHECK_REGISTRY",
    "LedgerEntry",
    "LiveCheckResult",
    "Lockfile",
    "LockfileError",
    "MerkleDirectoryReport",
    "PathEscapeError",
    "atomic_write_bytes",
    "atomic_write_text",
    "dumps_strict",
    "load_governance_config",
    "load_lockfile",
    "merkle_sha256_directory",
    "pin_lockfile",
    "bounded_glob", "resolve_confined",
    "run_live_check",
    "sha256_file",
    "strict_failures",
    "verify_from_config",
]

from enter_core.governance.cache import (
    CacheManifest,
    CacheVerificationState,
    compute_cache_key,
    digest_ordered_variants,
    verify_cache_entry,
)
from enter_core.governance.gates import (
    EvidenceAxisState,
    EvidenceStateVector,
    GateEvaluation,
    GateStatus,
    ReconciliationRecord,
    StudyFinding,
    evaluate_five_gates,
    reconcile_studies,
)
