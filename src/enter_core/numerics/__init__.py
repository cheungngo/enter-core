"""Layer 1 numerical primitives."""

from enter_core.numerics.logspace import KLChernoffOut, kl_chernoff_tail_bound, log_chi2_sf, log_norm_sf, logsumexp
from enter_core.numerics.psd import (
    NearestCorrOut,
    SingularityGuardOut,
    SpectralPavingOut,
    nearest_correlation_higham,
    psd_sqrt,
    signed_matrix_singularity_guard,
    spectral_paving_regularize,
)

from enter_core.numerics.psd import BlockRPavingOut, block_diagonal_r_paving
from enter_core.numerics.sequential import SequentialPValueOut, kl_chernoff_sequential_pvalue

__all__ = [
    "kl_chernoff_sequential_pvalue",
    "block_diagonal_r_paving",
    "SequentialPValueOut",
    "BlockRPavingOut",
    "KLChernoffOut",
    "NearestCorrOut",
    "SingularityGuardOut",
    "SpectralPavingOut",
    "kl_chernoff_tail_bound",
    "log_chi2_sf",
    "log_norm_sf",
    "logsumexp",
    "nearest_correlation_higham",
    "psd_sqrt",
    "signed_matrix_singularity_guard",
    "spectral_paving_regularize",
]
