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

WHICH UNCERTAINTY ON THE RELIABILITY MATTERS
  Not the spread of the estimate across random splits: averaging over more
  splits drives that toward zero and it says nothing about how well 81 drugs
  pin the correlation down. What matters is sampling uncertainty over the
  drugs, which does not shrink with more splits, so the interval here comes
  from a Fisher z transform on the number of drugs and is propagated through
  Spearman-Brown.

HOW THE TWO CONCLUSIONS DEPEND ON IT, IN OPPOSITE DIRECTIONS
  The corrected slope is b/R and its standard error se/R, so the distance below
  one is (1 - b/R)/(se/R) = (R - b)/se, linear in R with slope 1/se. The ridge
  head therefore needs R not too LOW, and the fusion head needs R not too HIGH:
  every 0.01 of R moves the fusion head about 0.01/0.0423 = 0.24 standard
  errors toward significance. An earlier version of this file had that the
  wrong way round and said the fusion conclusion did not need room in the
  estimate; it is the one that needs it most.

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


def reliability(R, mask, preds, rng, n_drugs: int) -> dict:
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
    sb = lambda r: 2 * r / (1 + r)
    # Drug-level sampling interval, which is the one that bounds the claims.
    # Fisher z on the number of drugs scored in both halves; the across-split
    # sd is reported too but is not what the conclusions turn on.
    z, sez = np.arctanh(h), 1.0 / np.sqrt(max(n_drugs - 3, 1))
    lo, hi = np.tanh(z - 1.96 * sez), np.tanh(z + 1.96 * sez)
    return {"r_half_mean": h, "r_half_sd_across_splits": float(np.std(halves)),
            "n_drugs_for_ci": int(n_drugs),
            "r_half_ci95": [float(lo), float(hi)],
            "r_full_spearman_brown": float(sb(h)),
            "r_full_ci95": [float(sb(lo)), float(sb(hi))],
            "splits_used": len(halves)}


def main() -> None:
    d = np.load(ROOT / "work" / "almanac" / "almanac_features.npz")
    R, mask = d["R"], d["mask"]
    R = np.where(mask > 0, np.nan_to_num(R), 0.0)
    prior_preds = baseline_cell_mean(R, mask)
    rng = np.random.default_rng(0)

    n_drugs = int(np.isfinite(per_drug_pcc(R, mask, prior_preds,
                                      np.arange(R.shape[0]))).sum())
    rel = reliability(R, mask, prior_preds, rng, n_drugs)
    rf = rel["r_full_spearman_brown"]
    print(f"  prior reliability, {rel['splits_used']} random half-splits")
    print(f"    half-split r      {rel['r_half_mean']:.4f}  "
          f"95% CI over {rel['n_drugs_for_ci']} drugs "
          f"[{rel['r_half_ci95'][0]:.4f}, {rel['r_half_ci95'][1]:.4f}]")
    print(f"    Spearman-Brown R  {rf:.4f}  "
          f"[{rel['r_full_ci95'][0]:.4f}, {rel['r_full_ci95'][1]:.4f}]"
          f"  <- the attenuation factor")
    print(f"    (across-split sd {rel['r_half_sd_across_splits']:.4f}, which "
          f"shrinks with more splits and is NOT what bounds the claims)\n")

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

    # The sweep. (R - b)/se is linear in R, so a reader can redo this by hand,
    # but printing it removes the need to and makes the breaking point explicit.
    lo, hi = rel["r_full_ci95"]
    print(f"\n  how each conclusion moves with R, over its 95% interval "
          f"[{lo:.3f}, {hi:.3f}]")
    print(f"    {'R':>6} {'ridge slope':>12} {'SE<1':>7} {'fusion slope':>13} {'SE<1':>7}")
    sweep = []
    for Rv in [lo, 0.80, 0.85, rf, 0.90, hi, 1.0]:
        row = {"R": float(Rv)}
        for key, tag in (("ridge_raw", "ridge"), ("fusion_raw", "fusion")):
            b = res[key]["T2"]["ols_slope"]; se = res[key]["T2"]["slope_se"]
            row[tag] = {"slope": float(b / Rv), "se_below_one": float((Rv - b) / se)}
        sweep.append(row)
        print(f"    {Rv:6.3f} {row['ridge']['slope']:12.4f} "
              f"{row['ridge']['se_below_one']:7.2f} {row['fusion']['slope']:13.4f} "
              f"{row['fusion']['se_below_one']:7.2f}")
    out["sensitivity"] = sweep
    # Where each conclusion would fail, at the 2 SE line.
    # How deep each bound goes. A reviewer who widens the interval will look,
    # and the two bounds are not equally secure: measured in standard errors of
    # R itself the ridge threshold is far clear of the lower arm while the
    # fusion one is barely clear of the upper arm. Both still hold at 99.9%,
    # which is worth checking rather than asserting either way.
    h = rel["r_half_mean"]
    sez = 1.0 / np.sqrt(max(rel["n_drugs_for_ci"] - 3, 1))
    se_R = abs(2 / (1 + h) ** 2 * (1 - h ** 2) * sez)
    out["se_of_R_delta_method"] = float(se_R)
    out["intervals"] = {}
    for lvl, crit in (("95", 1.959964), ("99", 2.575829), ("99.9", 3.290527)):
        z0 = np.arctanh(h)
        lo_l = 2 * np.tanh(z0 - crit * sez) / (1 + np.tanh(z0 - crit * sez))
        hi_l = 2 * np.tanh(z0 + crit * sez) / (1 + np.tanh(z0 + crit * sez))
        out["intervals"][lvl] = [float(lo_l), float(hi_l)]
    out["breaks_at_R"] = {}
    for key, tag in (("ridge_raw", "ridge"), ("fusion_raw", "fusion")):
        b = res[key]["T2"]["ols_slope"]; se = res[key]["T2"]["slope_se"]
        out["breaks_at_R"][tag] = {"below_one_needs_R_above": float(b + 2 * se),
                                   "in_ci": bool(lo <= b + 2 * se <= hi)}
        thr = b + 2 * se
        arm = lo if tag == "ridge" else hi
        out["breaks_at_R"][tag]["se_of_R_beyond_nearest_arm"] = \
            float(abs(thr - arm) / se_R)
        out["breaks_at_R"][tag]["outside_all_intervals"] = all(
            not (a_ <= thr <= b_) for a_, b_ in out["intervals"].values())
        print(f"    {tag}: reaches 2 SE below one at R = {thr:.4f}"
              f" ({'inside' if lo <= thr <= hi else 'outside'} the 95% interval,"
              f" {abs(thr - arm) / se_R:.2f} SE(R) beyond its nearest arm,"
              f" outside 99.9% too: "
              f"{out['breaks_at_R'][tag]['outside_all_intervals']})")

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
