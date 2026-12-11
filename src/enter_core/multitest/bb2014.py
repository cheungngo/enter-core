"""Benjamini-Bogomolov (2014) two-level selective inference fixing B1-B3."""

from __future__ import annotations

import math
from dataclasses import dataclass
from enum import Enum
from typing import Mapping, Sequence

import numpy as np

from enter_core.claims.decorators import claim
from enter_core.combine.simes import simes
from enter_core.multitest.stepup import AdjustMethod, adjust_pvalues
from enter_core.types.pvalue import PValue, Tail
from enter_core.types.result import Flag, FlagCode, Provenance, Result


class WithinDependence(str, Enum):
    PRDS = "PRDS"
    ARBITRARY = "ARBITRARY"


class FamilyDependence(str, Enum):
    INDEPENDENT = "INDEPENDENT"
    ARBITRARY = "ARBITRARY"


@dataclass(frozen=True, slots=True)
class BB2014Out:
    selected_families: tuple[str, ...]
    family_pvalues: dict[str, PValue]
    within_rejected: dict[str, tuple[bool, ...]]
    effective_within_q: float
    n_families: int
    n_selected_families: int
    n_total_rejections: int


@claim("MULTITEST.BB2014")
def bb2014(
    families: Mapping[str, Sequence[PValue]],
    *,
    q1: float = 0.05,
    q2: float = 0.05,
    family_dependence: FamilyDependence = FamilyDependence.INDEPENDENT,
    within_dependence: WithinDependence = WithinDependence.PRDS,
    screen_pvalues: Mapping[str, PValue] | None = None,
) -> Result[BB2014Out]:
    """Two-level selective inference (Benjamini & Bogomolov 2014; Enter-TWAS prop:bb).

    - Fix B1: PRDS uses Simes for family screening; ARBITRARY uses Bonferroni.
    - Fix B2: INDEPENDENT uses q2 * R / L; ARBITRARY uses BY-penalized screening + conservative within q.
    - Fix B3: screen_pvalues must cover ALL families or be None.
    """
    if not families:
        raise ValueError("families must be a non-empty mapping.")
    if not (0.0 < q1 <= 1.0) or not (0.0 < q2 <= 1.0):
        raise ValueError("q1 and q2 must lie in (0, 1].")

    fam_names = list(families.keys())
    if screen_pvalues is not None:
        if set(screen_pvalues.keys()) != set(fam_names):
            raise ValueError(
                "screen_pvalues must cover all families or be None (fix B3); "
                f"mismatch={set(screen_pvalues.keys()) ^ set(fam_names)}"
            )

    fam_p: dict[str, PValue] = {}
    for name in fam_names:
        pvs = families[name]
        if len(pvs) == 0:
            raise ValueError(f"Family {name!r} has no p-values.")
        if screen_pvalues is not None:
            sp = screen_pvalues[name]
            if not isinstance(sp, PValue):
                raise TypeError(f"screen_pvalues[{name!r}] must be PValue.")
            fam_p[name] = sp
        elif within_dependence is WithinDependence.PRDS:
            fam_p[name] = simes(pvs).value.pvalue
        else:
            # Fix B1: Bonferroni family p-value under ARBITRARY within-family dependence
            min_lp = min(pv.logp for pv in pvs)
            fam_p[name] = PValue(min(0.0, min_lp + math.log(len(pvs))), tail=Tail.OMNIBUS)

    flags: list[Flag] = []
    screen_method = (
        AdjustMethod.BH if family_dependence is FamilyDependence.INDEPENDENT else AdjustMethod.BY
    )
    if family_dependence is FamilyDependence.ARBITRARY or within_dependence is WithinDependence.ARBITRARY:
        flags.append(
            Flag(
                FlagCode.CONSERVATIVE_ARBITRARY_DEP,
                {
                    "family_dependence": family_dependence.value,
                    "within_dependence": within_dependence.value,
                },
            )
        )

    L = len(fam_names)
    screen_res = adjust_pvalues([fam_p[n] for n in fam_names], method=screen_method, alpha=q1)
    selected = tuple(n for n, rej in zip(fam_names, screen_res.value.rejected) if rej)
    R = len(selected)

    within_rejected: dict[str, tuple[bool, ...]] = {}
    if R == 0:
        eff_q = 0.0
        for name in fam_names:
            within_rejected[name] = tuple(False for _ in families[name])
    else:
        c_L = 1.0 if family_dependence is FamilyDependence.INDEPENDENT else float(
            np.sum(1.0 / np.arange(1, L + 1, dtype=float))
        )
        eff_q = (q2 * R) / (L * c_L)
        within_method = (
            AdjustMethod.BH if within_dependence is WithinDependence.PRDS else AdjustMethod.BY
        )
        sel_set = set(selected)
        for name in fam_names:
            if name in sel_set:
                wres = adjust_pvalues(families[name], method=within_method, alpha=eff_q)
                within_rejected[name] = wres.value.rejected
            else:
                within_rejected[name] = tuple(False for _ in families[name])

    total_rej = sum(sum(1 for b in mask if b) for mask in within_rejected.values())
    entry = bb2014.__enter_claim__  # type: ignore[attr-defined]
    return Result(
        value=BB2014Out(
            selected_families=selected,
            family_pvalues=fam_p,
            within_rejected=within_rejected,
            effective_within_q=eff_q,
            n_families=L,
            n_selected_families=R,
            n_total_rejections=total_rej,
        ),
        flags=tuple(flags),
        provenance=Provenance(
            claim_id=entry.id,
            function="enter_core.multitest.bb2014.bb2014",
            params={
                "q1": q1,
                "q2": q2,
                "family_dependence": family_dependence.value,
                "within_dependence": within_dependence.value,
            },
            rubric=entry.to_rubric(),
        ),
        schema="enter_core/multitest@1",
    )
