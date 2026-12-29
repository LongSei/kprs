"""E8/E9: does the submitted cell kernel collapse to the identity, and does a
unit-consistent cell bandwidth change the headline?

Reproduces the submitted headline path exactly (scripts/run_main.py with
gdsc2_full.npz, cell_scgpt_full_avg.npy, drug_ecfp4_chemberta_cat.npy, literal
pathway indicator, eps=0.02), then swaps only the cell kernel.

Run from software/code/:
    python scripts/revision/e8_e9_cell_kernel.py --out results/revision/e8_e9_cell_kernel.json
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from kprs.kernels import median_bandwidth, rbf_cosine_kernel  # noqa: E402
from kprs.metrics import bootstrap_ci  # noqa: E402
from kprs.nw import center_per_drug, evaluate_lodo, predict_lodo  # noqa: E402


def lodo_with_kc(Kc, Zd, R, mask, prior, rng=0):
    """Same loop as kprs.nw.predict_lodo, with the cell kernel passed in."""
    n, m = R.shape
    preds = np.full((n, m), np.nan)
    for j in range(m):
        other = np.arange(m) != j
        sigma_d = median_bandwidth(Zd[other], rng=rng)
        Rc, means = center_per_drug(R[:, other], mask[:, other])
        w = rbf_cosine_kernel(Zd[j:j + 1], Zd[other], sigma_d).ravel()
        w = w * prior[j][other]
        wsum = w.sum()
        mu_hat = float(w @ means / wsum) if wsum > 0 else float(np.mean(means))
        num = Rc @ w
        den = mask[:, other] @ w
        if Kc is not None:
            num = Kc @ num
            den = Kc @ den
        out = np.divide(num, den, out=np.zeros_like(num), where=den > 0)
        preds[:, j] = out + mu_hat
    return preds


def score(R, mask, preds):
    res = evaluate_lodo(R, mask, preds)
    pcc = np.asarray(res.per_drug_pcc)
    ci = bootstrap_ci(pcc[np.isfinite(pcc)], seed=0)
    return {"mean_pcc": res.mean_pcc, "median_pcc": res.median_pcc,
            "ci95": [float(ci[0]), float(ci[1])], "rmse": res.rmse,
            "per_drug_pcc": pcc.tolist()}


def offdiag_stats(K):
    off = K.copy()
    np.fill_diagonal(off, 0.0)
    rows = K.sum(axis=1)
    return {"max_offdiag": float(off.max()),
            "n_offdiag_gt_1e-6": int((off > 1e-6).sum()),
            "n_offdiag_gt_1e-3": int((off > 1e-3).sum()),
            "mean_self_weight_fraction": float(np.mean(np.diag(K) / rows)),
            "min_self_weight_fraction": float(np.min(np.diag(K) / rows))}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/processed/gdsc2_full.npz")
    ap.add_argument("--cell-embeddings", default="embeddings/cell_scgpt_full_avg.npy")
    ap.add_argument("--drug-embeddings", default="embeddings/drug_ecfp4_chemberta_cat.npy")
    ap.add_argument("--pathway-file", default="data/raw/gdsc/screened_compounds_rel_8.5.csv")
    ap.add_argument("--eps", type=float, default=0.02)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    t0 = time.time()
    d = np.load(args.data, allow_pickle=True)
    R, mask = d["R"], d["mask"]
    Zc = np.load(args.cell_embeddings)
    Zd = np.load(args.drug_embeddings)
    comp = pd.read_csv(args.pathway_file)
    comp["DRUG_ID"] = pd.to_numeric(comp["DRUG_ID"], errors="coerce")
    pw = dict(zip(comp["DRUG_ID"], comp["TARGET_PATHWAY"].fillna("Unknown")))
    pws = np.asarray([pw.get(int(i), "Unknown") for i in d["drug_ids"]], dtype=object)
    P = np.equal.outer(pws, pws).astype(np.float64)       # literal indicator, as run_main
    prior = P + args.eps * (1.0 - P)

    out = {"inputs": vars(args), "shapes": {"R": list(R.shape), "Zc": list(Zc.shape),
                                            "Zd": list(Zd.shape)}}
    nc = np.linalg.norm(Zc, axis=1)
    nd = np.linalg.norm(Zd, axis=1)
    out["row_norms"] = {"cell_min": float(nc.min()), "cell_max": float(nc.max()),
                        "drug_min": float(nd.min()), "drug_max": float(nd.max())}

    # Submitted cell geometry, exactly as predict_lodo computes it.
    S = Zc @ Zc.T
    iu = np.triu_indices_from(S, k=1)
    dist = 1.0 - S[iu]
    sigma_c = median_bandwidth(Zc, rng=0)
    out["cell_geometry"] = {
        "sigma_c_submitted": sigma_c,
        "dist_quantiles": {q: float(np.quantile(dist, float(q)))
                           for q in ["0", "0.001", "0.01", "0.1", "0.5", "0.9", "1"]},
        "n_pairs_dist_le_0": int((dist <= 0).sum()),
    }
    Kc_sub = rbf_cosine_kernel(Zc, Zc, sigma_c)
    out["Kc_submitted"] = offdiag_stats(Kc_sub)

    # E8: headline via the submitted function, then identity cell kernel.
    preds_sub, sig = predict_lodo(Zc, Zd, R, mask, drug_prior=P, eps=args.eps)
    out["headline_submitted"] = score(R, mask, preds_sub)
    out["headline_submitted"]["sigmas"] = [float(sig[0]), float(sig[1])]
    preds_id = lodo_with_kc(None, Zd, R, mask, prior)
    out["identity_cell_kernel"] = score(R, mask, preds_id)
    sel = mask.astype(bool)
    out["identity_vs_submitted_max_abs_pred_diff"] = float(
        np.nanmax(np.abs(preds_id[sel] - preds_sub[sel])))

    # E9: unit-consistent cell bandwidth, 2 sigma^2 = scale * median distance.
    # The rule (scale = 1) is fixed in advance; other scales are sensitivity only.
    dmed = float(np.median(np.clip(dist, 0.0, None)))
    out["E9_rule"] = "2*sigma_c^2 = scale * median cosine distance; scale=1 is the a-priori rule"
    out["E9_corrected"] = {}
    for scale in [0.25, 0.5, 1.0, 2.0, 4.0]:
        s = float(np.sqrt(scale * dmed / 2.0))
        Kc = rbf_cosine_kernel(Zc, Zc, s)
        r = score(R, mask, lodo_with_kc(Kc, Zd, R, mask, prior))
        r.update({"sigma_c": s, "Kc": offdiag_stats(Kc)})
        out["E9_corrected"][str(scale)] = r
        print(f"E9 scale={scale}: sigma_c={s:.4g} pcc={r['mean_pcc']:.4f}", flush=True)

    out["wall_seconds"] = time.time() - t0
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(out, indent=1))
    print("headline", out["headline_submitted"]["mean_pcc"],
          "identity", out["identity_cell_kernel"]["mean_pcc"],
          "maxdiff", out["identity_vs_submitted_max_abs_pred_diff"])
    print("Kc_submitted", out["Kc_submitted"])
    print("saved", args.out)


if __name__ == "__main__":
    main()
