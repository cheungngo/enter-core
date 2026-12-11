"""Registry of live cache integrity checks; unknown check names fail closed."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Callable


@dataclass(frozen=True, slots=True)
class LiveCheckResult:
    check_name: str
    passed: bool
    status: str
    detail: str


CheckFn = Callable[[Path], LiveCheckResult]


def _check_nonempty_file(path: Path) -> LiveCheckResult:
    if not path.is_file():
        return LiveCheckResult("nonempty_file", False, "MISSING_FILE", f"Not a file: {path}")
    sz = path.stat().st_size
    return LiveCheckResult(
        "nonempty_file",
        sz > 0,
        "PASS" if sz > 0 else "EMPTY_FILE",
        f"size_bytes={sz}",
    )


def _check_parquet_nonempty_rows(path: Path) -> LiveCheckResult:
    if not path.is_file():
        return LiveCheckResult("parquet_nonempty_rows", False, "MISSING_FILE", f"Not a file: {path}")
    try:
        import pyarrow.parquet as pq  # type: ignore[import-untyped]

        meta = pq.read_metadata(path)
        n_rows = int(meta.num_rows)
        return LiveCheckResult(
            "parquet_nonempty_rows",
            n_rows > 0,
            "PASS" if n_rows > 0 else "EMPTY_PARQUET",
            f"num_rows={n_rows}",
        )
    except ImportError:
        return LiveCheckResult(
            "parquet_nonempty_rows",
            False,
            "MISSING_PYARROW_EXTRA",
            "Install enter-core[parquet] to run parquet_nonempty_rows.",
        )
    except Exception as exc:
        return LiveCheckResult("parquet_nonempty_rows", False, "PARQUET_ERROR", str(exc))


LIVE_CHECK_REGISTRY: dict[str, CheckFn] = {
    "nonempty_file": _check_nonempty_file,
    "parquet_nonempty_rows": _check_parquet_nonempty_rows,
}


def run_live_check(check_name: str, path: Path) -> LiveCheckResult:
    """Execute a registered live check; unknown check names fail closed with UNKNOWN_CHECK."""
    fn = LIVE_CHECK_REGISTRY.get(check_name)
    if fn is None:
        return LiveCheckResult(
            check_name=check_name,
            passed=False,
            status="UNKNOWN_CHECK",
            detail=f"Unregistered live check {check_name!r} rejected (fail-closed).",
        )
    return fn(path)
