#!/usr/bin/env python3
"""Does the compressed slope survive correction for error in the prior?

The paper now says each head's per-drug correlation rises with the
per-cell-line mean's but at a slope below one, 0.587 and 0.860, so a head falls
further behind the easier a drug is. Regressing head on prior attenuates that
slope toward zero when the prior is itself measured with error, and it is: a
per-drug correlation over 56 cell lines is an estimate, not a known quantity.
So "below one" has a mechanical pull in exactly the direction the claim needs,
and a true slope of one would still be measured below one.

THE CORRECTION
  observed_slope = true_slope * reliability(X)
so the reliability of the prior's own per-drug score is the whole question.
Error in the head's score, the Y here, inflates the standard error and does not
bias the slope, so it is reported for context only.

HOW RELIABILITY IS ESTIMATED
  Split the cell lines in half at random, score every drug twice, once in each
  half, and correlate the two scores across drugs. That is the reliability of a
  half-length estimate; Spearman-Brown rescales it to the full 56 cells:
      r_full = 2 * r_half / (1 + r_half)
  Averaged over many random splits, because any one split is itself noisy.
  The cell-mean prediction for a cell is that cell's mean over the other drugs,
  which does not depend on which cells are in the split, so the two halves score
  the same predictions on disjoint cells.

PREDICTIONS, WRITTEN BEFORE THE NUMBERS WERE SEEN
  If reliability is high, near 0.95, the correction is small and both slopes
  stay below one, the ridge head's by a wide margin.
  If reliability is near 0.6, the ridge slope corrects to about 0.98 and the
  claim does NOT survive for either head as a statement about one head.
  Either way the RATIO 0.8597 / 0.5873 = 1.464 is untouched, because both heads
  are regressed on the same prior with the same measurement error, so a common
  attenuation factor cancels. That comparison survives whatever this returns.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from scipy import stats

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "software" / "code"))

from kprs.baselines import baseline_cell_mean  # noqa: E402

N_SPLITS = 400
MIN_PER_HALF = 3   # a Pearson over fewer than three points is not a number


def per_drug_pcc(R, mask, preds, cells) -> np.ndarray:
    """Per-drug Pearson restricted to a subset of cell lines."""
    out = np.full(R.shape[1], np.nan)
    for j in range(R.shape[1]):
        sel = cells[mask[cells, j] > 0]
        if len(sel) < MIN_PER_HALF:
            continue
        y, p = R[sel, j], preds[sel, j]
        if np.std(y) < 1e-12 or np.std(p) < 1e-12:
            continue
        out[j] = np.corrcoef(y, p)[0, 1]
    return out


def reliability(R, mask, preds, rng) -> dict:
    halves = []
    n = R.shape[0]
    for _ in range(N_SPLITS):
        perm = rng.permutation(n)
        a, b = perm[: n // 2], perm[n // 2:]
        pa, pb = per_drug_pcc(R, mask, preds, a), per_drug_pcc(R, mask, preds, b)
        ok = np.isfinite(pa) & np.isfinite(pb)
        if ok.sum() > 10:
            halves.append(np.corrcoef(pa[ok], pb[ok])[0, 1])
    h = float(np.mean(halves))
    return {"r_half_mean": h, "r_half_sd": float(np.std(halves)),
            "r_full_spearman_brown": float(2 * h / (1 + h)),
            "splits_used": len(halves)}


def main() -> None:
    d = np.load(ROOT / "work" / "almanac" / "almanac_features.npz")
    R, mask = d["R"], d["mask"]
    R = np.where(mask > 0, np.nan_to_num(R), 0.0)
    prior_preds = baseline_cell_mean(R, mask)
    rng = np.random.default_rng(0)

    rel = reliability(R, mask, prior_preds, rng)
    rf = rel["r_full_spearman_brown"]
    print(f"  prior reliability, {rel['splits_used']} random half-splits")
    print(f"    half-split r      {rel['r_half_mean']:.4f} "
          f"(sd {rel['r_half_sd']:.4f})")
    print(f"    Spearman-Brown    {rf:.4f}  <- the attenuation factor\n")

    res = json.loads((ROOT / "data" / "results"
                      / "almanac_margin_test.json").read_text())
    out = {"prior_reliability": rel, "heads": {}}
    slopes = {}
    for key in ("ridge_raw", "fusion_raw"):
        e = res[key]
        s, se = e["T2"]["ols_slope"], e["T2"]["slope_se"]
        cs, cse = s / rf, se / rf
        slopes[key] = cs
        below = (1 - cs) / cse
        out["heads"][key] = {"name": e["name"], "observed_slope": s,
                             "observed_se": se, "corrected_slope": cs,
                             "corrected_se": cse,
                             "se_below_one_observed": (1 - s) / se,
                             "se_below_one_corrected": below,
                             "survives": bool(cs < 1 and below > 2)}
        print(f"  {e['name']}")
        print(f"    observed   {s:.4f} +/- {se:.4f}  "
              f"({(1 - s) / se:5.1f} SE below 1)")
        print(f"    corrected  {cs:.4f} +/- {cse:.4f}  "
              f"({below:5.1f} SE below 1)  -> "
              f"{'SURVIVES' if out['heads'][key]['survives'] else 'DOES NOT SURVIVE'}")

    ratio_obs = res["fusion_raw"]["T2"]["ols_slope"] / res["ridge_raw"]["T2"]["ols_slope"]
    ratio_cor = slopes["fusion_raw"] / slopes["ridge_raw"]
    out["ratio"] = {"observed": ratio_obs, "corrected": ratio_cor,
                    "note": "a common attenuation factor cancels in the ratio, "
                            "so this is unchanged by the correction"}
    print(f"\n  fusion/ridge slope ratio: observed {ratio_obs:.4f}, "
          f"corrected {ratio_cor:.4f}  (identical by construction)")

    p = ROOT / "data" / "results" / "almanac_attenuation.json"
    p.write_text(json.dumps(out, indent=1))
    print(f"  wrote {p.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
