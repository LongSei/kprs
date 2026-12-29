"""E3: per-drug RMSE and the drug-offset channel.  E4: pathway coverage.

Uses the submitted configurations unchanged:
  strict LODO headline  = literal pathway indicator, eps=0.02, inductive sigma_d
  grouped (Table 3)     = conservative prior, count-balance eps, global sigmas,
                          outer folds seed 2027; two-step KRR uses the lambdas
                          recorded in results/reviewer_analyses.json; the fusion
                          head uses the saved predictions results/grouped_fusion.npy.

Run from software/code/:
    python scripts/revision/e3_e4_offset_coverage.py --out results/revision/e3_e4_offset_coverage.json
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

CODE = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(CODE))
from kprs.kernels import median_bandwidth, pathway_prior_matrix, rbf_cosine_kernel  # noqa: E402
from kprs.metrics import bootstrap_ci  # noqa: E402
from kprs.nw import center_per_drug, pearson  # noqa: E402

UNKNOWN = ("", "unknown", "unclassified", "other")


def labels_for(d):
    t = pd.read_csv(CODE / "data/raw/gdsc/screened_compounds_rel_8.5.csv")
    t["DRUG_ID"] = pd.to_numeric(t["DRUG_ID"], errors="coerce")
    mp = dict(zip(t["DRUG_ID"], t["TARGET_PATHWAY"].fillna("Unknown")))
    return np.asarray([mp.get(int(x), "Unknown") for x in d["drug_ids"]], dtype=object)


def predict(Kc, Zd, R, mask, test, train, prior, sigma_d=None):
    """Residual channel and two offsets (kernel-interpolated, global) per test drug."""
    Rc, means = center_per_drug(R[:, train], mask[:, train])
    sd = sigma_d if sigma_d is not None else median_bandwidth(Zd[train], rng=0)
    out = {k: np.full((R.shape[0], len(test)), np.nan) for k in ["kernel", "global"]}
    for c, j in enumerate(test):
        w = rbf_cosine_kernel(Zd[j:j + 1], Zd[train], sd).ravel() * prior[j, train]
        num = Kc @ (Rc @ w)
        den = Kc @ (mask[:, train] @ w)
        res = np.divide(num, den, out=np.zeros_like(num), where=den > 0)
        mu_k = float(w @ means / w.sum()) if w.sum() > 0 else float(means.mean())
        out["kernel"][:, c] = res + mu_k
        out["global"][:, c] = res + float(means.mean())
    return out


def metrics(R, mask, P):
    m = R.shape[1]
    pcc, rmse, bias = (np.full(m, np.nan) for _ in range(3))
    for j in range(m):
        s = mask[:, j].astype(bool) & np.isfinite(P[:, j])
        if s.sum() < 2:
            continue
        e = P[s, j] - R[s, j]
        pcc[j] = pearson(R[s, j], P[s, j])
        rmse[j] = np.sqrt(np.mean(e ** 2))
        bias[j] = e.mean()
    allsel = mask.astype(bool) & np.isfinite(P)
    f = np.isfinite(rmse)
    ci_r = bootstrap_ci(rmse[f], seed=0)
    ci_p = bootstrap_ci(pcc[np.isfinite(pcc)], seed=0)
    return {"mean_pcc": float(np.nanmean(pcc)), "pcc_ci95": [float(ci_p[0]), float(ci_p[1])],
            "rmse_overall": float(np.sqrt(np.mean((P[allsel] - R[allsel]) ** 2))),
            "mean_per_drug_rmse": float(np.nanmean(rmse)),
            "per_drug_rmse_ci95": [float(ci_r[0]), float(ci_r[1])],
            "median_per_drug_rmse": float(np.nanmedian(rmse)),
            "rms_offset_error": float(np.sqrt(np.nanmean(bias ** 2))),
            "mean_abs_offset_error": float(np.nanmean(np.abs(bias))),
            "per_drug_pcc": pcc.tolist(), "per_drug_rmse": rmse.tolist(),
            "per_drug_offset_error": bias.tolist()}


def paired(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    k = np.isfinite(a) & np.isfinite(b)
    r = wilcoxon(a[k], b[k])
    return {"mean_diff": float(np.mean(a[k] - b[k])), "a_lower": int(np.sum(a[k] < b[k])),
            "a_higher": int(np.sum(a[k] > b[k])), "n": int(k.sum()), "p": float(r.pvalue)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    t0 = time.time()
    d = np.load(CODE / "data/processed/gdsc2_full.npz", allow_pickle=True)
    R = np.asarray(d["R"], float)
    mask = np.asarray(d["mask"], float)
    R = np.where(mask > 0, R, 0.0)
    Zc = np.load(CODE / "embeddings/cell_scgpt_full_avg.npy").astype(float)
    Zd = np.load(CODE / "embeddings/drug_ecfp4_chemberta_cat.npy").astype(float)
    labels = labels_for(d)
    n, m = R.shape
    norm = np.asarray([str(x).strip().lower() for x in labels])
    known = ~np.isin(norm, UNKNOWN)
    out = {}

    # ---------------- E4: coverage ----------------
    cats = Counter(str(x) for x in labels)
    sizes = Counter(str(x) for x, k in zip(labels, known) if k)
    out["E4_coverage"] = {
        "n_drugs": int(m), "n_known": int(known.sum()), "n_unknown_like": int((~known).sum()),
        "unknown_like_breakdown": {k: int(v) for k, v in cats.items()
                                   if k.strip().lower() in UNKNOWN},
        "n_known_pathways": len(sizes),
        "known_pathway_sizes": dict(sorted(sizes.items(), key=lambda kv: -kv[1])),
        "n_known_singletons": int(sum(1 for v in sizes.values() if v == 1)),
    }

    literal = np.equal.outer(labels, labels).astype(float)
    lit_prior = literal + 0.02 * (1 - literal)
    sigma_c = median_bandwidth(Zc, rng=0)
    Kc = rbf_cosine_kernel(Zc, Zc, sigma_c)

    # ---------------- strict LODO ----------------
    allj = np.arange(m)
    P_k = np.full((n, m), np.nan)
    P_g = np.full((n, m), np.nan)
    for j in range(m):
        o = predict(Kc, Zd, R, mask, [j], allj[allj != j], lit_prior)
        P_k[:, j], P_g[:, j] = o["kernel"][:, 0], o["global"][:, 0]
    tot = (R * mask).sum(1, keepdims=True)
    cnt = mask.sum(1, keepdims=True)
    P_cm = np.divide(tot - R * mask, cnt - mask, out=np.full(R.shape, np.nan),
                     where=(cnt - mask) > 0)
    strict = {"kprs_kernel_offset": metrics(R, mask, P_k),
              "kprs_global_offset": metrics(R, mask, P_g),
              "cell_mean": metrics(R, mask, P_cm)}
    out["E3_strict"] = {k: {x: v for x, v in s.items() if not x.startswith("per_drug")}
                        for k, s in strict.items()}
    out["E3_strict_paired_rmse"] = {
        "kprs_kernel_vs_global_offset": paired(strict["kprs_kernel_offset"]["per_drug_rmse"],
                                               strict["kprs_global_offset"]["per_drug_rmse"]),
        "kprs_vs_cell_mean": paired(strict["kprs_kernel_offset"]["per_drug_rmse"],
                                    strict["cell_mean"]["per_drug_rmse"])}
    pk = np.asarray(strict["kprs_kernel_offset"]["per_drug_pcc"])
    pc = np.asarray(strict["cell_mean"]["per_drug_pcc"])
    out["E4_strict_by_annotation"] = {
        grp: {"n": int(sel.sum()), "kprs_mean_pcc": float(np.nanmean(pk[sel])),
              "cell_mean_mean_pcc": float(np.nanmean(pc[sel])),
              "paired_pcc": paired(pk[sel], pc[sel]) if sel.sum() > 5 else None}
        for grp, sel in [("annotated", known), ("unannotated", ~known)]}

    # ---------------- grouped (Table 3 configuration) ----------------
    cons = pathway_prior_matrix(labels)
    norm_known = known
    ratios = []
    for j, lab in enumerate(labels):
        if norm_known[j]:
            same = int(np.sum((labels == lab) & norm_known)) - 1
            diff = m - 1 - same
            if same > 0 and diff > 0:
                ratios.append(same / diff)
    beps = float(np.median(ratios))
    g_prior = cons + beps * (1 - cons)
    sd_g = median_bandwidth(Zd)
    rng = np.random.default_rng(2027)
    folds = [np.asarray(x, int) for x in np.array_split(rng.permutation(m), 5)]
    ra = json.loads((CODE / "results/reviewer_analyses.json").read_text())
    sel = ra["grouped_lodo_controls"]["selections"]
    Kchem = rbf_cosine_kernel(Zd, Zd, sd_g)
    Kd = Kchem * g_prior
    evals, evecs = np.linalg.eigh(Kc)
    G = {k: np.full((n, m), np.nan) for k in ["kprs_kernel", "kprs_global", "cell_mean", "krr"]}
    for f, test in enumerate(folds):
        train = np.setdiff1d(allj, test)
        o = predict(Kc, Zd, R, mask, test, train, g_prior, sigma_d=sd_g)
        G["kprs_kernel"][:, test], G["kprs_global"][:, test] = o["kernel"], o["global"]
        den = mask[:, train].sum(1)
        cm = np.divide((R[:, train] * mask[:, train]).sum(1), den,
                       out=np.full(n, np.nan), where=den > 0)
        G["cell_mean"][:, test] = cm[:, None]
        lc, ld = sel[f]["lambda_cell"], sel[f]["lambda_drug"]
        Rc, means = center_per_drug(R[:, train], mask[:, train])
        shrink = np.clip(evals, 0, None) / (np.clip(evals, 0, None) + lc)
        smooth = evecs @ (shrink[:, None] * (evecs.T @ Rc))
        Wt = np.linalg.solve(Kd[np.ix_(train, train)] + ld * np.eye(len(train)),
                             Kd[np.ix_(train, test)])
        gm = float(np.mean(means))
        G["krr"][:, test] = smooth @ Wt + (gm + (means - gm) @ Wt)[None, :]
    fus = np.load(CODE / "results/grouped_fusion.npy")
    out["grouped_fusion_npy_shape"] = list(fus.shape)
    grouped = {k: metrics(R, mask, v) for k, v in G.items()}
    if fus.shape == R.shape:
        grouped["interaction_fusion"] = metrics(R, mask, fus)
    out["count_balance_eps"] = beps
    out["E3_grouped"] = {k: {x: v for x, v in s.items() if not x.startswith("per_drug")}
                         for k, s in grouped.items()}
    out["E3_grouped_paired_rmse"] = {
        f"kprs_vs_{k}": paired(grouped["kprs_kernel"]["per_drug_rmse"], s["per_drug_rmse"])
        for k, s in grouped.items() if k != "kprs_kernel"}
    out["per_drug"] = {"strict": {k: {x: s[x] for x in ["per_drug_pcc", "per_drug_rmse",
                                                         "per_drug_offset_error"]}
                                  for k, s in strict.items()},
                       "grouped": {k: {x: s[x] for x in ["per_drug_pcc", "per_drug_rmse",
                                                          "per_drug_offset_error"]}
                                   for k, s in grouped.items()},
                       "labels": [str(x) for x in labels]}
    out["wall_seconds"] = time.time() - t0
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(out, indent=1))
    for blk in ["E4_coverage", "E3_strict", "E3_strict_paired_rmse", "E4_strict_by_annotation",
                "E3_grouped", "E3_grouped_paired_rmse"]:
        print(blk, json.dumps(out[blk], indent=1)[:3000], flush=True)
    print("saved", args.out)


if __name__ == "__main__":
    main()
