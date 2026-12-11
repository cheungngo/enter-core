"""Public testing helpers and deterministic fixtures for downstream packages (cgr_enter, Enter-TWAS)."""

from __future__ import annotations

import numpy as np

from enter_core.ld.blocks import BlockDiagonalLD, LDBlock
from enter_core.meta.harmonise import Compartment, DomainCone, EAFKind, MolecularLayer, Polarity, Stage, TypedEffect


def make_ar1_ld(p: int, rho: float = 0.6) -> np.ndarray:
    """Create a p x p AR(1) correlation matrix R_{ij} = rho^|i-j|."""
    idx = np.arange(p)
    return rho ** np.abs(idx[:, None] - idx[None, :])


def make_block_ld(n_blocks: int = 3, block_size: int = 6, rho: float = 0.5) -> BlockDiagonalLD:
    blocks = []
    for b in range(n_blocks):
        vids = tuple(f"rs_{b}_{i}" for i in range(block_size))
        blocks.append(LDBlock(block_id=f"blk_{b}", variant_ids=vids, matrix=make_ar1_ld(block_size, rho)))
    return BlockDiagonalLD(blocks=tuple(blocks))


def make_sample_cone(layer: MolecularLayer = MolecularLayer.EQTL) -> DomainCone:
    return DomainCone(
        compartment=Compartment.CNS_CORTEX,
        stage=Stage.ADULT,
        polarity=Polarity.DISEASE_LIABILITY,
        layer=layer,
    )


def make_sample_effect(
    *,
    variant_id: str = "rs123",
    gene: str = "GRIN2A",
    beta: float = 0.25,
    se: float = 0.05,
    ea: str = "A",
    oa: str = "G",
    eaf: float | None = 0.30,
    eaf_kind: EAFKind = EAFKind.EAF,
    layer: MolecularLayer = MolecularLayer.EQTL,
    n_samples: int = 500,
) -> TypedEffect:
    return TypedEffect(
        variant_id=variant_id,
        gene=gene,
        trait="SCZ",
        ancestry="EUR",
        genome_build="GRCh38",
        effect_scale="SD",
        effect_allele=ea,
        other_allele=oa,
        beta=beta,
        se=se,
        cone=make_sample_cone(layer),
        eaf=eaf,
        eaf_kind=eaf_kind,
        n_samples=n_samples,
    )
