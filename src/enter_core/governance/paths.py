"""Root-confined path resolution rejecting absolute paths, '..' traversal, and escaping symlinks."""

from __future__ import annotations

from pathlib import Path, PurePath


class PathEscapeError(ValueError):
    """Raised when a relative path attempts to escape its confined root directory."""


def resolve_confined(root: str | Path, rel: str | Path) -> Path:
    """Resolve `rel` inside `root`, rejecting absolute paths, '..', and escaping symlinks."""
    root_path = Path(root).resolve(strict=False)
    rel_pure = PurePath(rel)
    if rel_pure.is_absolute():
        raise PathEscapeError(f"Absolute path rejected under confined root: {rel!r}")
    if ".." in rel_pure.parts:
        raise PathEscapeError(f"Parent traversal ('..') rejected under confined root: {rel!r}")

    candidate = root_path.joinpath(*rel_pure.parts)
    # Walk each component to detect symlinks escaping root
    resolved = candidate.resolve(strict=False)
    try:
        resolved.relative_to(root_path)
    except ValueError as exc:
        raise PathEscapeError(
            f"Resolved path {resolved} escapes confined root {root_path} (possible symlink escape)."
        ) from exc
    return resolved


def bounded_glob(
    root: str | Path,
    patterns: tuple[str, ...] | list[str],
    *,
    max_depth: int = 2,
) -> list[Path]:
    """FUSE-safe bounded-depth file discovery (strictly prohibits recursive os.walk/rglob).

    Scans *root* up to ``max_depth`` levels (hard-capped at 2) and verifies every matched
    path remains confined inside *root*.
    """
    if max_depth < 0 or max_depth > 2:
        raise ValueError(f"max_depth must be in [0, 2] for FUSE-safe Drive scanning; got {max_depth}")
    root_path = Path(root).resolve(strict=False)
    if not root_path.exists() or not root_path.is_dir():
        return []

    found: list[Path] = []
    seen: set[Path] = set()
    prefixes = [""]
    if max_depth >= 1:
        prefixes.append("*/")
    if max_depth >= 2:
        prefixes.append("*/*/")

    for pref in prefixes:
        for pat in patterns:
            for cand in sorted(root_path.glob(f"{pref}{pat}")):
                if cand.is_file():
                    rel = cand.relative_to(root_path)
                    confined = resolve_confined(root_path, rel)
                    if confined not in seen:
                        seen.add(confined)
                        found.append(confined)
    return found
