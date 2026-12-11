"""SHA-256 file hashing and Merkle directory hashing with unlisted-file detection."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

from enter_core.governance.paths import resolve_confined


def sha256_file(path: str | Path, *, chunk_size: int = 1024 * 1024) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as fh:
        while True:
            chunk = fh.read(chunk_size)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


@dataclass(frozen=True, slots=True)
class MerkleDirectoryReport:
    merkle_sha256: str
    declared_files: tuple[str, ...]
    observed_files: tuple[str, ...]
    unlisted_files: tuple[str, ...]
    missing_declared_files: tuple[str, ...]
    file_digests: dict[str, str]


def merkle_sha256_directory(
    directory: str | Path,
    *,
    declared_rel_files: Sequence[str] | None = None,
) -> MerkleDirectoryReport:
    """Hash both declared and observed files under `directory`; report UNLISTED_FILES."""
    root = Path(directory).resolve(strict=True)
    if not root.is_dir():
        raise NotADirectoryError(f"Expected directory: {root}")

    observed: list[str] = []
    for p in sorted(root.rglob("*")):
        if p.is_file():
            rel = p.relative_to(root).as_posix()
            observed.append(rel)

    obs_set = set(observed)
    if declared_rel_files is not None:
        decl_clean = sorted(Path(resolve_confined(root, r)).relative_to(root).as_posix() for r in declared_rel_files)
        decl_set = set(decl_clean)
        unlisted = sorted(obs_set - decl_set)
        missing_decl = sorted(decl_set - obs_set)
    else:
        decl_clean = list(observed)
        unlisted = []
        missing_decl = []

    file_digests: dict[str, str] = {}
    h = hashlib.sha256()
    for rel in observed:
        d = sha256_file(root / rel)
        file_digests[rel] = d
        h.update(f"{rel}:{d}\n".encode("utf-8"))

    return MerkleDirectoryReport(
        merkle_sha256=h.hexdigest(),
        declared_files=tuple(decl_clean),
        observed_files=tuple(observed),
        unlisted_files=tuple(unlisted),
        missing_declared_files=tuple(missing_decl),
        file_digests=file_digests,
    )
