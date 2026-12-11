"""Generate 50-digit mpmath golden reference fixtures for log-space ACAT."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import mpmath as mp


def acat_mpmath_logp(logps: list[float], weights: list[float]) -> float:
    mp.mp.dps = 60
    w_sum = mp.fsum(weights)
    t_val = mp.mpf(0)
    for lp, w in zip(logps, weights):
        p = mp.exp(mp.mpf(lp))
        wn = mp.mpf(w) / w_sum
        t_val += wn / mp.tan(mp.pi * p)
    # Exact survival function of standard Cauchy: atan2(1, T) / pi = acot(T) / pi
    pm = mp.atan2(mp.mpf(1), t_val) / mp.pi
    return float(mp.log(pm))


def main() -> None:
    out_dir = Path(__file__).resolve().parents[1]
    cases = [
        {"name": "moderate_equal", "logps": [-2.0, -5.0, -10.0], "weights": [1.0, 1.0, 1.0]},
        {"name": "extreme_z50", "logps": [-1254.0, -5.0, -1.0], "weights": [1.0, 1.0, 1.0]},
        {"name": "grid_minus700", "logps": [-700.0, -350.0, -100.0, -0.5], "weights": [0.4, 0.3, 0.2, 0.1]},
        {"name": "two_extreme_tied", "logps": [-400.0, -400.0], "weights": [0.5, 0.5]},
        {"name": "near_one_mixed", "logps": [-0.01, -0.05, -20.0], "weights": [1.0, 2.0, 3.0]},
        {"name": "all_large_p", "logps": [-0.02, -0.03, -0.04], "weights": [1.0, 1.0, 1.0]},
        {"name": "border_1e15", "logps": [-34.538776394910684, -35.0, -1.0], "weights": [1.0, 1.0, 1.0]},
    ]
    records = []
    for c in cases:
        ref_logp = acat_mpmath_logp(c["logps"], c["weights"])
        records.append({**c, "expected_logp": ref_logp})

    acat_path = out_dir / "mpmath_acat.json"
    acat_bytes = (json.dumps({"mpmath_version": mp.__version__, "dps": 60, "cases": records}, indent=2) + "\n").encode("utf-8")
    acat_path.write_bytes(acat_bytes)

    manifest = {
        "files": {
            "mpmath_acat.json": {
                "sha256": hashlib.sha256(acat_bytes).hexdigest(),
                "generator": "reference_data/generate/gen_mpmath_acat.py",
                "mpmath_version": mp.__version__,
            }
        }
    }
    (out_dir / "MANIFEST.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"Generated {acat_path} with {len(records)} 60-digit mpmath cases.")


if __name__ == "__main__":
    main()
