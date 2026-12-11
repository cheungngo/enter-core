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
