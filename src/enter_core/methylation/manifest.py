"""Pinned Illumina methylation array manifests (raw + unique-locus counts) and schema checks."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Mapping, Sequence

from enter_core.claims.decorators import claim
from enter_core.types.result import Provenance, Result

_EPICV2_SUFFIX_RE = re.compile(r"_[A-Z]{2}\d+$")

PLATFORM_MANIFESTS: dict[str, dict[str, object]] = {
    "450K": {
        "manifest_version": "HumanMethylation450_15017482_v1-2",
        "raw_probes": 485512,
        "unique_loci": 485512,
        "source": "Illumina 450K v1.2",
    },
    "EPICv1": {
        "manifest_version": "MethylationEPIC_v-1-0_B4",
        "raw_probes": 866836,
        "unique_loci": 865859,
        "source": "Illumina EPIC B4",
    },
    "EPICv2": {
        "manifest_version": "EPIC-8v2-0_A1",
        "raw_probes": 937690,
        "unique_loci": 930075,
        "source": "Illumina EPICv2 A1",
    },
}


def collapse_epicv2_probe_id(probe_id: str) -> str:
    """Strip EPICv2 replicate suffix (e.g. cg00000029_TC21 -> cg00000029)."""
    return _EPICV2_SUFFIX_RE.sub("", probe_id.strip())


@dataclass(frozen=True, slots=True)
class ManifestCheckOut:
    passed: bool
    status: str
    platform: str
    manifest_version: str
    n_observed_raw: int
    n_observed_unique: int
    expected_count: int
    qc_exclusions_total: int


@claim("METHYLATION.MANIFEST")
def check_probe_manifest(
    platform: str,
    *,
    observed_probe_ids: Sequence[str] | None = None,
    n_probes: int | None = None,
    qc_exclusions: Mapping[str, int] | None = None,
    collapse_epicv2_replicates: bool = True,
    tolerance: int = 500,
    probe_id_column_present: bool = True,
) -> Result[ManifestCheckOut]:
    """Validate methylation probe counts/IDs and schema orientation against pinned manifests."""
    if platform not in PLATFORM_MANIFESTS:
        raise ValueError(f"Unsupported platform {platform!r}; expected one of {sorted(PLATFORM_MANIFESTS)}.")
    meta = PLATFORM_MANIFESTS[platform]
    raw_total = int(meta["raw_probes"])  # type: ignore[arg-type]
    unique_total = int(meta["unique_loci"])  # type: ignore[arg-type]
    manifest_ver = str(meta["manifest_version"])
    excl_total = sum(int(v) for v in qc_exclusions.values()) if qc_exclusions else 0
    base_expected = unique_total if (platform == "EPICv2" and collapse_epicv2_replicates) else raw_total
    expected_count = base_expected - excl_total

    entry = check_probe_manifest.__enter_claim__  # type: ignore[attr-defined]
    if not probe_id_column_present:
        return Result(
            value=ManifestCheckOut(
                passed=False,
                status="SCHEMA_MISSING_PROBE_ID_COLUMN",
                platform=platform,
                manifest_version=manifest_ver,
                n_observed_raw=0,
                n_observed_unique=0,
                expected_count=expected_count,
                qc_exclusions_total=excl_total,
            ),
            flags=(),
            provenance=Provenance(
                claim_id=entry.id,
                function="enter_core.methylation.manifest.check_probe_manifest",
                params={"platform": platform, "manifest_version": manifest_ver},
                rubric=entry.to_rubric(),
            ),
            schema="enter_core/methylation_manifest@1",
        )

    if observed_probe_ids is not None:
        n_raw = len(observed_probe_ids)
        ids = (
            [collapse_epicv2_probe_id(pid) for pid in observed_probe_ids]
            if (platform == "EPICv2" and collapse_epicv2_replicates)
            else list(observed_probe_ids)
        )
        n_unique = len(set(ids))
        n_check = n_unique
    elif n_probes is not None:
        n_raw = int(n_probes)
        n_unique = int(n_probes)
        n_check = int(n_probes)
    else:
        raise ValueError("Provide either observed_probe_ids or n_probes.")

    if qc_exclusions is not None:
        passed = abs(n_check - expected_count) <= tolerance
    else:
        passed = int(0.80 * base_expected) <= n_check <= raw_total

    return Result(
        value=ManifestCheckOut(
            passed=passed,
            status="PROBE_COUNT_PASS" if passed else "PROBE_COUNT_FAIL",
            platform=platform,
            manifest_version=manifest_ver,
            n_observed_raw=n_raw,
            n_observed_unique=n_unique,
            expected_count=expected_count,
            qc_exclusions_total=excl_total,
        ),
        flags=(),
        provenance=Provenance(
            claim_id=entry.id,
            function="enter_core.methylation.manifest.check_probe_manifest",
            params={"platform": platform, "manifest_version": manifest_ver, "tolerance": tolerance},
            rubric=entry.to_rubric(),
        ),
        schema="enter_core/methylation_manifest@1",
    )
