"""Layer 3 cross-ancestry geometry and correlation primitives."""

from enter_core.cross_ancestry.jaccard_nulls import (
    CrossAncestryJaccardOut,
    DeletionTraceOut,
    cross_ancestry_jaccard_nulls,
    deletion_trace_overlap_check,
)
from enter_core.cross_ancestry.ld_decoupling import (
    MatchedPairLDOut,
    classify_cross_ancestry_ld_decoupling,
    compute_matched_pair_r2,
)
from enter_core.cross_ancestry.rank1 import Rank1LRTOut, rank1_lrt
from enter_core.cross_ancestry.rg import DeattenuatedRgOut, deattenuated_rg
from enter_core.cross_ancestry.subspace import (
    DeattenuationResult,
    EntropyNormalization,
    SubspaceRankOut,
    calibrated_deattenuated_r,
    calibrated_deattenuated_r_detailed,
    gavish_donoho_effective_rank,
    normalized_fragmentation_entropy,
)

__all__ = [
    "CrossAncestryJaccardOut",
    "DeattenuatedRgOut",
    "DeattenuationResult",
    "DeletionTraceOut",
    "EntropyNormalization",
    "MatchedPairLDOut",
    "Rank1LRTOut",
    "SubspaceRankOut",
    "calibrated_deattenuated_r",
    "calibrated_deattenuated_r_detailed",
    "classify_cross_ancestry_ld_decoupling",
    "compute_matched_pair_r2",
    "cross_ancestry_jaccard_nulls",
    "deattenuated_rg",
    "deletion_trace_overlap_check",
    "gavish_donoho_effective_rank",
    "normalized_fragmentation_entropy",
    "rank1_lrt",
]
