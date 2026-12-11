"""Cone-typed meta-analytic pooling (FE-IVW, PM-HKSJ, REML-HKSJ, GLS) and cascade holonomy audit.

Fixes H4-H6; incorporates Oai140 sample-size floor and P2-Holonomy-ST / prop:holonomy.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from enum import Enum
from typing import Sequence

import numpy as np
from scipy.stats import norm, t as student_t

from enter_core.claims.decorators import claim
from enter_core.meta.harmonise import MolecularLayer, TypedEffect
from enter_core.meta.heterogeneity import (
    HeterogeneityStats,
    compute_heterogeneity,
    paule_mandel_tau2,
    prediction_interval,
    reml_tau2,
)
from enter_core.types.pvalue import PValue, Tail
from enter_core.types.result import Flag, FlagCode, Provenance, Result


class PoolModel(str, Enum):
    FE_IVW = "FE_IVW"
    RE_PM_HKSJ = "RE_PM_HKSJ"
    RE_REML_HKSJ = "RE_REML_HKSJ"
    GLS = "GLS"


@dataclass(frozen=True, slots=True)
class PoolOut:
    beta: float
    se: float
    pvalue: PValue
    ci_95: tuple[float, float]
    pred_interval_95: tuple[float, float] | None
    heterogeneity: HeterogeneityStats
    k: int
    model: PoolModel
    hksj_truncated: bool
    df: float | None


@claim("META.POOL")
def pool_effects(
    effects: Sequence[TypedEffect],
    *,
    model: PoolModel = PoolModel.RE_PM_HKSJ,
    corr: np.ndarray | None = None,
    hksj_truncate_at_one: bool = True,
    min_study_n: int = 30,
) -> Result[PoolOut]:
    """Pool TypedEffect records within a single compatible biological cone and molecular layer.

    - Fix H4: Supplying `corr` with a non-GLS model raises ValueError.
    - Fix H5: GLS reports generalized Q and attaches condition number of V if ill-conditioned.
    - Fix H6: Pooling beta across distinct molecular layers or incompatible cones raises ValueError.
    - Oai140: Flags SMALL_SAMPLE_FLOOR if any study has n_samples < min_study_n.
    """
    if len(effects) == 0:
        raise ValueError("pool_effects requires at least one TypedEffect.")
    if corr is not None and model is not PoolModel.GLS:
        raise ValueError(
            f"Supplying a correlation matrix `corr` is only valid with PoolModel.GLS, got {model.value} (fix H4)."
        )
    if model is PoolModel.GLS and corr is None:
        raise ValueError("PoolModel.GLS requires an explicit correlation matrix `corr`.")

    # Fix H6: forbid pooling across molecular layers or distinct cones/scales/builds
    ref = effects[0]
    for eff in effects[1:]:
        if eff.cone.layer is not ref.cone.layer:
            raise ValueError(
                f"Cannot pool beta across distinct molecular layers ({ref.cone.layer.value} vs {eff.cone.layer.value}); "
                "combine layers at the test level only (fix H6)."
            )
        if eff.cone != ref.cone:
            raise ValueError(f"Incompatible biological cones: {ref.cone} vs {eff.cone}.")
        if eff.effect_scale != ref.effect_scale or eff.genome_build != ref.genome_build:
            raise ValueError("Effects must share identical effect_scale and genome_build.")

    betas = np.array([e.beta for e in effects], dtype=float)
    ses = np.array([e.se for e in effects], dtype=float)
    variances = ses ** 2
    k = len(effects)
    flags: list[Flag] = []

    # Oai140 Gaussian sample-size floor check
    small_ns = [e.n_samples for e in effects if e.n_samples is not None and e.n_samples < min_study_n]
    if small_ns:
        flags.append(Flag(FlagCode.SMALL_SAMPLE_FLOOR, {"min_n_observed": min(small_ns), "floor": min_study_n}))

    df: float | None = None
    tau2 = 0.0
    hksj_used_trunc = False

    if model is PoolModel.GLS:
        assert corr is not None
        R = np.asarray(corr, dtype=float)
        if R.shape != (k, k):
            raise ValueError(f"corr shape {R.shape} does not match k={k}.")
        V = np.outer(ses, ses) * R
        V = 0.5 * (V + V.T)
        cond_v = float(np.linalg.cond(V))
        if cond_v > 1e6 or not math.isfinite(cond_v):
            flags.append(Flag(FlagCode.ILL_CONDITIONED_V, {"cond_V": cond_v if math.isfinite(cond_v) else -1.0}))
        V_inv = np.linalg.inv(V)
        ones = np.ones(k, dtype=float)
        denom = float(ones @ V_inv @ ones)
        if denom <= 0.0:
            raise ValueError("GLS information matrix 1^T V^{-1} 1 is non-positive.")
        mu = float((ones @ V_inv @ betas) / denom)
        se_mu = math.sqrt(1.0 / denom)
        het = compute_heterogeneity(betas, variances, tau2=0.0, v_inv=V_inv, mu_gls=mu)
        z = mu / se_mu
        pv = PValue.from_z(z, two_sided=True)
        ci = (mu - 1.959963984540054 * se_mu, mu + 1.959963984540054 * se_mu)
        pi = None
    elif model is PoolModel.FE_IVW:
        w = 1.0 / variances
        sum_w = float(np.sum(w))
        mu = float(np.sum(w * betas) / sum_w)
        se_mu = math.sqrt(1.0 / sum_w)
        het = compute_heterogeneity(betas, variances, tau2=0.0)
        pv = PValue.from_z(mu / se_mu, two_sided=True)
        ci = (mu - 1.959963984540054 * se_mu, mu + 1.959963984540054 * se_mu)
        pi = None
    else:
        tau2 = (
            paule_mandel_tau2(betas, variances)
            if model is PoolModel.RE_PM_HKSJ
            else reml_tau2(betas, variances)
        )
        w = 1.0 / (variances + tau2)
        sum_w = float(np.sum(w))
        mu = float(np.sum(w * betas) / sum_w)
        var_dl = 1.0 / sum_w
        if k > 1:
            q_hksj = float(np.sum(w * (betas - mu) ** 2) / (k - 1))
            if hksj_truncate_at_one and q_hksj < 1.0:
                q_eff = 1.0
                hksj_used_trunc = True
            else:
                q_eff = max(q_hksj, 1e-15)
            se_mu = math.sqrt(q_eff * var_dl)
            df = float(k - 1)
            t_stat = abs(mu / se_mu)
            logp = min(0.0, float(student_t.logsf(t_stat, df=df)) + math.log(2.0))
            pv = PValue(logp, tail=Tail.TWO_SIDED)
            crit = float(student_t.ppf(0.975, df=df))
            ci = (mu - crit * se_mu, mu + crit * se_mu)
        else:
            se_mu = math.sqrt(var_dl)
            pv = PValue.from_z(mu / se_mu, two_sided=True)
            ci = (mu - 1.959963984540054 * se_mu, mu + 1.959963984540054 * se_mu)
        het = compute_heterogeneity(betas, variances, tau2=tau2)
        pi = prediction_interval(mu, se_mu, tau2, k)

    entry = pool_effects.__enter_claim__  # type: ignore[attr-defined]
    return Result(
        value=PoolOut(
            beta=mu,
            se=se_mu,
            pvalue=pv,
            ci_95=ci,
            pred_interval_95=pi,
            heterogeneity=het,
            k=k,
            model=model,
            hksj_truncated=hksj_used_trunc,
            df=df,
        ),
        flags=tuple(flags),
        provenance=Provenance(
            claim_id=entry.id,
            function="enter_core.meta.pooling.pool_effects",
            params={"model": model.value, "hksj_truncate_at_one": hksj_truncate_at_one, "k": k},
            rubric=entry.to_rubric(),
        ),
        schema="enter_core/meta_pool@1",
    )


@dataclass(frozen=True, slots=True)
class CascadeHolonomyOut:
    layers_ordered: tuple[MolecularLayer, ...]
    signs: tuple[int, ...]
    holonomy_sign_product: int
    n_sign_inversions: int
    consistent_direction: bool


@claim("META.CASCADE_HOLONOMY")
def cascade_holonomy_audit(
    layer_effects: Sequence[TypedEffect],
) -> Result[CascadeHolonomyOut]:
    """P2-Holonomy-ST & Enter-TWAS prop:holonomy: directional sign-product holonomy audit across layers.

    Audits directional consistency across molecular layers WITHOUT pooling beta across layers.
    """
    if len(layer_effects) < 2:
        raise ValueError("cascade_holonomy_audit requires at least 2 layer effects.")
    order_rank = {
        MolecularLayer.CAQTL: 0,
        MolecularLayer.MQTL: 1,
        MolecularLayer.SQTL_APA: 2,
        MolecularLayer.EQTL: 3,
        MolecularLayer.PQTL: 4,
        MolecularLayer.TWAS: 5,
    }
    ordered = sorted(layer_effects, key=lambda e: order_rank[e.cone.layer])
    layers = tuple(e.cone.layer for e in ordered)
    signs = tuple(1 if e.beta > 0 else (-1 if e.beta < 0 else 0) for e in ordered)
    inversions = sum(1 for a, b in zip(signs, signs[1:]) if a * b < 0)
    prod = 1
    for s in signs:
        prod *= s
    consistent = inversions == 0 and all(s != 0 for s in signs)
    entry = cascade_holonomy_audit.__enter_claim__  # type: ignore[attr-defined]
    return Result(
        value=CascadeHolonomyOut(
            layers_ordered=layers,
            signs=signs,
            holonomy_sign_product=prod,
            n_sign_inversions=inversions,
            consistent_direction=consistent,
        ),
        flags=(),
        provenance=Provenance(
            claim_id=entry.id,
            function="enter_core.meta.pooling.cascade_holonomy_audit",
            params={"n_layers": len(ordered)},
            rubric=entry.to_rubric(),
        ),
        schema="enter_core/cascade_holonomy@1",
    )
