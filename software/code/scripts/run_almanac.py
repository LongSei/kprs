#!/usr/bin/env python3
"""Replicate the paper's matched control on an independent screen: NCI-ALMANAC.

Reviewer xbeV's fourth weakness at ICLR was that "the external validation is
limited. Experiments are restricted mainly to GDSCv2 and GDSC1, both historical
cancer-screening datasets". GDSC1 is an earlier release of the same screen, so
it does not answer that. NCI-ALMANAC does: a different laboratory, a different
panel (NCI-60), and a different response metric (percent growth at fixed
concentrations rather than a fitted log IC50).

The question this script asks is the paper's central one, nothing else:

    under strict leave-one-drug-out, does a head trained on response labels
    over frozen features beat predicting each cell line's mean response?

Protocol, matched to the paper:
  * strict LODO: predicting drug j removes column j of R and of the mask;
  * the head sees the same frozen features the estimator would, concatenated
    [cell embedding, drug fingerprint], and is fit to response labels;
  * ridge penalty chosen per fold on a held-out fifth of the *training* drugs,
    so a loss cannot be blamed on under-tuning;
  * both the raw target and the per-drug residualised target, because reviewer
    xHvj asked whether the poor ridge result was a target-scaling artefact;
  * mean per-drug Pearson, the paper's headline metric, with a bootstrap CI
    over drug tasks and a paired Wilcoxon against the per-cell-line mean.

Inputs come from ``work/almanac/almanac_aligned.npz``, built by the ALMANAC
preparation step: 56 cell lines that already carry a frozen scGPT embedding
from the GDSC work, by 84 compounds whose structure the NCI CACTUS resolver
returns for their NSC identifier.

The additive offset is not estimated here. Per-drug Pearson is invariant to it,
and this script reports correlation only; RMSE on ALMANAC is not comparable to
the paper's log IC50 units and is reported for completeness, not for comparison
across datasets.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "software" / "code"))

from kprs.baselines import baseline_cell_mean  # noqa: E402
from kprs.metrics import bootstrap_ci, paired_wilcoxon, per_drug_metrics  # noqa: E402

ALPHAS = (0.1, 1.0, 10.0, 100.0, 1000.0)
FP_BITS = 2048
FP_RADIUS = 2


def ecfp4(smiles: list[str]) -> np.ndarray:
    """ECFP4 bit vectors, the paper's chemical feature."""
    from rdkit import Chem, RDLogger
    from rdkit.Chem import rdFingerprintGenerator

    RDLogger.DisableLog("rdApp.*")
    gen = rdFingerprintGenerator.GetMorganGenerator(
        radius=FP_RADIUS, fpSize=FP_BITS)
    out = np.zeros((len(smiles), FP_BITS), dtype=np.float64)
    bad = []
    for i, s in enumerate(smiles):
        mol = Chem.MolFromSmiles(s)
        if mol is None:
            bad.append(i)
            continue
        out[i] = gen.GetFingerprintAsNumPy(mol)
    if bad:
        print(f"  warning: {len(bad)} SMILES did not parse: rows {bad[:8]}")
    return out


def pairs_of(mask: np.ndarray, drugs: np.ndarray) -> np.ndarray:
    """Observed (cell, drug) index pairs restricted to ``drugs``."""
    sub = np.zeros_like(mask, dtype=bool)
    sub[:, drugs] = True
    return np.argwhere(sub & (mask > 0))


def drug_means(R: np.ndarray, mask: np.ndarray, drugs: np.ndarray) -> np.ndarray:
    """Per-drug mean over observed cells, nan-safe, indexed by drug column."""
    m = R.shape[1]
    out = np.zeros(m)
    for k in drugs:
        sel = mask[:, k] > 0
        if sel.any():
            out[k] = float(R[sel, k].mean())
    return out


def per_drug_pcc_on_pairs(R: np.ndarray, pairs: np.ndarray,
                          yhat: np.ndarray) -> float:
    """Mean per-drug Pearson over the drugs appearing in ``pairs``."""
    vals = []
    for k in np.unique(pairs[:, 1]):
        sel = pairs[:, 1] == k
        if sel.sum() < 3:
            continue
        y = R[pairs[sel, 0], k]
        p = yhat[sel]
        if np.std(y) < 1e-12 or np.std(p) < 1e-12:
            continue
        vals.append(float(np.corrcoef(y, p)[0, 1]))
    return float(np.mean(vals)) if vals else float("nan")


class _RidgePath:
    """Ridge over one training set, solved for several penalties cheaply.

    Forming the Gram matrix dominates the cost here (n is a few thousand,
    p is 2560), and it does not depend on the penalty. Building it once and
    running a Cholesky solve per penalty turns five full fits into one Gram
    plus five small solves, which is what makes a per-drug tuned sweep over
    84 folds finish in minutes rather than an hour. The fitted coefficients
    are identical to sklearn's Ridge on a centred design.
    """

    def __init__(self, X: np.ndarray, y: np.ndarray):
        self.xm = X.mean(axis=0)
        self.ym = float(y.mean())
        Xc = X - self.xm
        self.G = Xc.T @ Xc
        self.b = Xc.T @ (y - self.ym)
        self.p = X.shape[1]

    def solve(self, alpha: float) -> np.ndarray:
        from scipy.linalg import cho_factor, cho_solve
        A = self.G + alpha * np.eye(self.p)
        return cho_solve(cho_factor(A, lower=True), self.b)

    def predict(self, X: np.ndarray, w: np.ndarray) -> np.ndarray:
        return (X - self.xm) @ w + self.ym


def trained_head_lodo(Zc: np.ndarray, Zd: np.ndarray, R: np.ndarray,
                      mask: np.ndarray, residual: bool,
                      seed: int = 0) -> tuple[np.ndarray, list]:
    """Strict LODO ridge head with the penalty tuned inside each fold."""
    m = R.shape[1]
    preds = np.full(R.shape, np.nan)
    audit = []

    def design(p: np.ndarray) -> np.ndarray:
        return np.hstack([Zc[p[:, 0]], Zd[p[:, 1]]])

    def target(p: np.ndarray, drugs: np.ndarray) -> np.ndarray:
        y = R[p[:, 0], p[:, 1]]
        if residual:
            y = y - drug_means(R, mask, drugs)[p[:, 1]]
        return y

    for j in range(m):
        avail = np.setdiff1d(np.arange(m), [j])
        rng = np.random.default_rng(seed + j)
        sh = rng.permutation(avail)
        n_val = max(1, len(sh) // 5)
        val, fit = sh[:n_val], sh[n_val:]

        pv = pairs_of(mask, val)
        if len(pv) < 10:
            continue
        p_fit = pairs_of(mask, fit)
        path = _RidgePath(design(p_fit), target(p_fit, fit))
        Xv = design(pv)
        scores = {}
        for a in ALPHAS:
            yhat = path.predict(Xv, path.solve(a))
            if residual:
                yhat = yhat + drug_means(R, mask, val)[pv[:, 1]]
            scores[a] = per_drug_pcc_on_pairs(R, pv, yhat)
        best = max(scores, key=lambda a: (scores[a] if np.isfinite(scores[a])
                                          else -np.inf))

        pt = pairs_of(mask, np.array([j]))
        if len(pt) < 3:
            continue
        p_all = pairs_of(mask, avail)
        full = _RidgePath(design(p_all), target(p_all, avail))
        v = full.predict(design(pt), full.solve(best))
        # Per-drug Pearson is invariant to an additive per-drug offset, so the
        # cold-start offset is left at zero rather than estimated. It would
        # change RMSE and nothing this script concludes.
        preds[pt[:, 0], j] = v
        audit.append({"drug": int(j), "alpha": best,
                      "val_pcc": {str(k): (None if not np.isfinite(x) else round(x, 5))
                                  for k, x in scores.items()}})
    return preds, audit


def report(name: str, R: np.ndarray, mask: np.ndarray,
           preds: np.ndarray) -> dict:
    pcc = per_drug_metrics(R, mask, preds, "pearson")
    rmse = per_drug_metrics(R, mask, preds, "rmse")
    ok = np.isfinite(pcc)
    lo, hi = bootstrap_ci(pcc[ok])
    out = {"name": name, "mean_pcc": float(np.nanmean(pcc)),
           "ci": [float(lo), float(hi)], "mean_rmse": float(np.nanmean(rmse)),
           "n_drugs": int(ok.sum()), "per_drug_pcc": pcc.tolist()}
    print(f"  {name:34s} PCC {out['mean_pcc']:.4f} "
          f"[{lo:.4f}, {hi:.4f}]   RMSE {out['mean_rmse']:.3f}   "
          f"n={out['n_drugs']}")
    return out


def main() -> None:
    d = np.load(ROOT / "work" / "almanac" / "almanac_aligned.npz",
                allow_pickle=True)
    R, mask, Zc = d["R"], d["mask"], d["Zc"]
    R = np.where(mask > 0, np.nan_to_num(R), 0.0)
    smiles = [str(s) for s in d["smiles"]]

    print(f"  NCI-ALMANAC aligned: {R.shape[0]} cells x {R.shape[1]} drugs, "
          f"{100 * mask.mean():.1f}% observed\n")

    Zd = ecfp4(smiles)
    keep = Zd.sum(axis=1) > 0
    if not keep.all():
        print(f"  dropping {int((~keep).sum())} drugs with empty fingerprints")
        R, mask, Zd = R[:, keep], mask[:, keep], Zd[keep]

    # Row-normalise, as the estimator does, so the head sees the same geometry.
    Zc = Zc / np.maximum(np.linalg.norm(Zc, axis=1, keepdims=True), 1e-12)
    Zd = Zd / np.maximum(np.linalg.norm(Zd, axis=1, keepdims=True), 1e-12)

    results = {}
    results["cell_mean"] = report("per-cell-line mean",
                                  R, mask, baseline_cell_mean(R, mask))

    for tag, residual in (("ridge head, raw target", False),
                          ("ridge head, residual target", True)):
        preds, audit = trained_head_lodo(Zc, Zd, R, mask, residual=residual)
        key = "ridge_residual" if residual else "ridge_raw"
        results[key] = report(tag, R, mask, preds)
        results[key]["alpha_audit"] = audit

    base = np.array(results["cell_mean"]["per_drug_pcc"])
    print()
    for key in ("ridge_raw", "ridge_residual"):
        head = np.array(results[key]["per_drug_pcc"])
        both = np.isfinite(base) & np.isfinite(head)
        w = paired_wilcoxon(head[both], base[both])
        wins = int((head[both] > base[both]).sum())
        results[key]["vs_cell_mean"] = {
            "wins": wins, "n": int(both.sum()),
            "delta": float(np.mean(head[both] - base[both])), **w}
        print(f"  {key:16s} beats the cell mean on {wins}/{int(both.sum())} "
              f"drugs, mean delta {np.mean(head[both] - base[both]):+.4f}, "
              f"p = {w.get('p', float('nan')):.3g}")

    out = ROOT / "data" / "results" / "almanac.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(results, indent=1))
    print(f"\n  wrote {out.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
