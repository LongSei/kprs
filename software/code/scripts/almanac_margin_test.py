#!/usr/bin/env python3
"""Does the heads' margin over the naive prior really fall as the prior improves?

The claim under test came out of looking at which drugs the trained heads beat
the per-cell-line mean on: 8 drugs shared by both heads, on which the prior
itself scores 0.0494 against 0.5653 on the other 73. That is a subgroup chosen
after seeing the outcome, contrasted with its own complement, which is the shape
that produces a large gap whether or not the mechanism is real. So the claim is
retested here over all 81 drugs, with no subgroup.

PREDICTIONS, WRITTEN BEFORE THE NUMBERS WERE SEEN
  If the mechanism is real:
    T1  Spearman(prior, margin) is negative AND more negative than the
        permutation null below.
    T2  Spearman(prior, head) is well below the 1.0 that perfect tracking would
        give, and the OLS slope of head on prior is below 1.
    T3  The win rate falls monotonically, or close to it, across quartiles of
        the prior's own score.
  If the mechanism is an artefact of the selection:
    T1 sits inside the null, T2 shows the head tracking the prior, and T3 is
    flat.

WHY T1 NEEDS A NULL AT ALL
  margin = head - prior, so the prior appears on both sides with opposite
  signs, and corr(head - prior, prior) is biased negative even when head and
  prior are independent: the statistic carries -var(prior). A plain negative
  coefficient therefore proves nothing. The null permutes the head's per-drug
  scores across drugs, which destroys the pairing while keeping both marginal
  distributions and the whole mechanical bias. The question T1 actually asks is
  whether the observed coefficient is more negative than that floor.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from scipy import stats

ROOT = Path(__file__).resolve().parents[3]
N_PERM = 20000


def report(name: str, prior: np.ndarray, head: np.ndarray, rng) -> dict:
    ok = np.isfinite(prior) & np.isfinite(head)
    p, h = prior[ok], head[ok]
    margin = h - p
    out: dict = {"name": name, "n_drugs": int(ok.sum())}

    # T1: observed against a permutation null that contains the same bias.
    obs = stats.spearmanr(p, margin).statistic
    null = np.empty(N_PERM)
    for i in range(N_PERM):
        null[i] = stats.spearmanr(p, rng.permutation(h) - p).statistic
    p_val = float((null <= obs).mean())
    out["T1"] = {"observed": float(obs), "null_mean": float(null.mean()),
                 "null_2.5pct": float(np.percentile(null, 2.5)),
                 "p_one_sided": p_val}

    # T2: the artefact-free version. Does the head track the prior?
    rho = stats.spearmanr(p, h)
    slope, intercept, r, pv, se = stats.linregress(p, h)
    out["T2"] = {"spearman_prior_head": float(rho.statistic),
                 "p": float(rho.pvalue), "ols_slope": float(slope),
                 "slope_se": float(se)}

    # T3: win rate by quartile of the prior's own score, no selection.
    q = np.quantile(p, [0.25, 0.5, 0.75])
    bins = np.digitize(p, q)
    out["T3"] = [{"quartile": int(b) + 1, "n": int((bins == b).sum()),
                  "prior_median": float(np.median(p[bins == b])),
                  "win_rate": float((h[bins == b] > p[bins == b]).mean())}
                 for b in range(4)]
    return out


def main() -> None:
    r = json.loads((ROOT / "data" / "results" / "almanac.json").read_text())
    prior = np.array(r["cell_mean"]["per_drug_pcc"], dtype=float)
    rng = np.random.default_rng(0)

    results = {}
    for key, label in (("ridge_raw", "ridge head"),
                       ("fusion_raw", "fusion head")):
        head = np.array(r[key]["per_drug_pcc"], dtype=float)
        res = report(label, prior, head, rng)
        results[key] = res
        t1, t2 = res["T1"], res["T2"]
        print(f"\n  {label}  (n = {res['n_drugs']} drugs)")
        print(f"    T1 Spearman(prior, margin) = {t1['observed']:+.4f}")
        print(f"       permutation null mean   = {t1['null_mean']:+.4f}  "
              f"2.5th pct {t1['null_2.5pct']:+.4f}")
        print(f"       one-sided p vs the null = {t1['p_one_sided']:.4f}"
              f"   -> {'beyond' if t1['p_one_sided'] < 0.05 else 'INSIDE'} the null")
        print(f"    T2 Spearman(prior, head)   = {t2['spearman_prior_head']:+.4f}"
              f"  (p = {t2['p']:.3g})")
        print(f"       OLS slope of head~prior = {t2['ols_slope']:+.4f}"
              f" +/- {t2['slope_se']:.4f}")
        print("    T3 win rate by quartile of the prior's own score:")
        for q in res["T3"]:
            print(f"       Q{q['quartile']}  n={q['n']:2d}  "
                  f"prior median {q['prior_median']:+.4f}  "
                  f"win rate {q['win_rate']:.3f}")

    out = ROOT / "data" / "results" / "almanac_margin_test.json"
    out.write_text(json.dumps({"n_permutations": N_PERM, **results}, indent=1))
    print(f"\n  wrote {out.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
