"""E10: label-free configuration as the strict-LODO headline.
E5: query pathway predicted from structure, or corrupted with label noise.
E6: harder novelty: pathway-held-out and scaffold/near-neighbour-held-out LODO.

Base configuration (label-free): conservative pathway prior (Unknown/Other/
Unclassified are not a shared block), count-balance eps, inductive median sigma_d,
submitted cell kernel.  The cell-mean baseline always uses the same reference
drugs as K-PRS.

Run from software/code/ (needs rdkit for E6):
    python scripts/revision/e5_e6_e10_pathway_novelty.py --out results/revision/e5_e6_e10.json
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

CODE = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(CODE))
from kprs.kernels import median_bandwidth, rbf_cosine_kernel  # noqa: E402
from kprs.metrics import bootstrap_ci  # noqa: E402
from kprs.nw import center_per_drug, pearson  # noqa: E402

UNKNOWN = ("", "unknown", "unclassified", "other")


def gate_row(q_label, q_known, ref_labels, ref_known, eps):
    same = (ref_labels == q_label) & ref_known & q_known
    return np.where(same, 1.0, eps)


def predict_one(Kc, Zd, R, mask, j, train, gate):
    Rc, means = center_per_drug(R[:, train], mask[:, train])
    sd = median_bandwidth(Zd[train], rng=0)
    w = rbf_cosine_kernel(Zd[j:j + 1], Zd[train], sd).ravel() * gate
    num = Kc @ (Rc @ w)
    den = Kc @ (mask[:, train] @ w)
    res = np.divide(num, den, out=np.zeros_like(num), where=den > 0)
    mu = float(w @ means / w.sum()) if w.sum() > 0 else float(means.mean())
    return res + mu


def cell_mean_one(R, mask, train):
    den = mask[:, train].sum(1)
    return np.divide((R[:, train] * mask[:, train]).sum(1), den,
                     out=np.full(R.shape[0], np.nan), where=den > 0)


def drug_pcc(R, mask, j, p):
    s = mask[:, j].astype(bool) & np.isfinite(p)
    return pearson(R[s, j], p[s]), float(np.sqrt(np.mean((p[s] - R[s, j]) ** 2)))


def summ(pcc, rmse=None):
    pcc = np.asarray(pcc, float)
    f = np.isfinite(pcc)
    ci = bootstrap_ci(pcc[f], seed=0)
    o = {"mean_pcc": float(pcc[f].mean()), "ci95": [float(ci[0]), float(ci[1])],
         "n": int(f.sum())}
    if rmse is not None:
        o["mean_per_drug_rmse"] = float(np.nanmean(rmse))
    return o


def paired(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    k = np.isfinite(a) & np.isfinite(b)
    return {"mean_diff": float(np.mean(a[k] - b[k])), "a_wins": int(np.sum(a[k] > b[k])),
            "n": int(k.sum()), "p": float(wilcoxon(a[k], b[k]).pvalue)}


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
    t = pd.read_csv(CODE / "data/raw/gdsc/screened_compounds_rel_8.5.csv")
    t["DRUG_ID"] = pd.to_numeric(t["DRUG_ID"], errors="coerce")
    mp = dict(zip(t["DRUG_ID"], t["TARGET_PATHWAY"].fillna("Unknown")))
    labels = np.asarray([mp.get(int(x), "Unknown") for x in d["drug_ids"]], dtype=object)
    known = ~np.isin(np.asarray([str(x).strip().lower() for x in labels]), UNKNOWN)
    n, m = R.shape
    allj = np.arange(m)
    ratios = []
    for j, lab in enumerate(labels):
        if known[j]:
            same = int(np.sum((labels == lab) & known)) - 1
            if same > 0 and (m - 1 - same) > 0:
                ratios.append(same / (m - 1 - same))
    eps = float(np.median(ratios))
    Kc = rbf_cosine_kernel(Zc, Zc, median_bandwidth(Zc, rng=0))
    Kchem_full = rbf_cosine_kernel(Zd, Zd, median_bandwidth(Zd, rng=0))
    out = {"eps_count_balance": eps}

    def run(query_label_fn, train_fn=None, tag=""):
        pk, pc, rk = np.full(m, np.nan), np.full(m, np.nan), np.full(m, np.nan)
        for j in range(m):
            train = allj[allj != j] if train_fn is None else train_fn(j)
            if len(train) < 10:
                continue
            ql, qk = query_label_fn(j)
            g = gate_row(ql, qk, labels[train], known[train], eps)
            p = predict_one(Kc, Zd, R, mask, j, train, g)
            pk[j], rk[j] = drug_pcc(R, mask, j, p)
            pc[j], _ = drug_pcc(R, mask, j, cell_mean_one(R, mask, train))
        return pk, pc, rk

    true_q = lambda j: (labels[j], known[j])  # noqa: E731

    # ---------------- E10: label-free headline ----------------
    pk, pc, rk = run(true_q)
    out["E10_label_free_strict"] = {"kprs": summ(pk, rk), "cell_mean": summ(pc),
                                    "paired_vs_cell_mean": paired(pk, pc)}
    base_pk = pk.copy()
    print("E10", out["E10_label_free_strict"], flush=True)

    # ---------------- E5a: no query annotation (chemistry-only row) ----------------
    pk0, _, _ = run(lambda j: ("__none__", False))
    out["E5_no_query_annotation"] = {"kprs": summ(pk0), "paired_vs_cell_mean": paired(pk0, pc),
                                     "paired_vs_true_labels": paired(pk0, base_pk)}

    # ---------------- E5b: query pathway predicted from structure ----------------
    pred = {}
    for kneigh in [1, 5]:
        hits, lab_pred = [], {}
        for j in range(m):
            cand = np.flatnonzero(known & (allj != j))
            order = cand[np.argsort(-Kchem_full[j, cand])][:kneigh]
            votes = {}
            for c in order:
                votes[labels[c]] = votes.get(labels[c], 0.0) + Kchem_full[j, c]
            lp = max(votes, key=votes.get)
            lab_pred[j] = lp
            if known[j]:
                hits.append(lp == labels[j])
        pkp, _, _ = run(lambda j, lp=lab_pred: (lp[j], True))
        pred[f"knn{kneigh}"] = {"label_accuracy_on_annotated": float(np.mean(hits)),
                                "kprs": summ(pkp), "paired_vs_cell_mean": paired(pkp, pc),
                                "paired_vs_true_labels": paired(pkp, base_pk)}
        print("E5 pred", kneigh, pred[f"knn{kneigh}"], flush=True)
    out["E5_predicted_query_pathway"] = pred

    # ---------------- E5c: label noise on the query pathway ----------------
    kp = sorted({str(x) for x, k in zip(labels, known) if k})
    noise = {}
    for rate in [0.1, 0.25, 0.5]:
        means, pv = [], []
        for seed in range(3):
            rng = np.random.default_rng(100 + seed)
            flip = rng.random(m) < rate
            alt = {j: rng.choice([p for p in kp if p != str(labels[j])]) for j in range(m)}
            pkn, _, _ = run(lambda j, f=flip, a=alt: (a[j], True) if (f[j] and known[j])
                            else (labels[j], known[j]))
            means.append(float(np.nanmean(pkn)))
            pv.append(paired(pkn, pc))
        noise[str(rate)] = {"mean_pcc_per_seed": means, "mean": float(np.mean(means)),
                            "sd": float(np.std(means)), "paired_vs_cell_mean_per_seed": pv}
        print("E5 noise", rate, noise[str(rate)]["mean"], flush=True)
    out["E5_query_label_noise"] = noise

    # ---------------- E6a: pathway-held-out ----------------
    def drop_pathway(j):
        keep = allj != j
        if known[j]:
            keep &= ~((labels == labels[j]) & known)
        return allj[keep]
    pk6, pc6, rk6 = run(true_q, drop_pathway)
    out["E6_pathway_held_out"] = {
        "all": {"kprs": summ(pk6, rk6), "cell_mean": summ(pc6), "paired": paired(pk6, pc6)},
        "annotated_only": {"kprs": summ(pk6[known]), "cell_mean": summ(pc6[known]),
                           "paired": paired(pk6[known], pc6[known])}}
    print("E6 pathway", out["E6_pathway_held_out"]["annotated_only"], flush=True)

    # ---------------- E6b: scaffold / near-neighbour held-out ----------------
    try:
        from rdkit import Chem, DataStructs
        from rdkit.Chem import AllChem
        from rdkit.Chem.Scaffolds import MurckoScaffold
        smiles = [str(s) for s in np.load(CODE / "data/processed/drug_smiles_final.npy",
                                          allow_pickle=True)]
        mols = [Chem.MolFromSmiles(s) if s else None for s in smiles]
        scaf = []
        for mo in mols:
            try:
                scaf.append(MurckoScaffold.MurckoScaffoldSmiles(
                    mol=MurckoScaffold.MakeScaffoldGeneric(
                        MurckoScaffold.GetScaffoldForMol(mo))) if mo else None)
            except Exception:
                scaf.append(None)
        fps = [AllChem.GetMorganFingerprintAsBitVect(mo, 2, nBits=2048) if mo else None
               for mo in mols]
        T = np.zeros((m, m))
        for i in range(m):
            for k in range(m):
                if fps[i] is not None and fps[k] is not None:
                    T[i, k] = DataStructs.TanimotoSimilarity(fps[i], fps[k])
        valid = np.asarray([s is not None for s in scaf])
        out["E6_structure_info"] = {"n_valid_mol": int(valid.sum()),
                                    "n_unique_generic_scaffolds": len({s for s in scaf if s})}
        for name, fn in {
            "generic_scaffold_held_out": lambda j: allj[(allj != j) & ~(
                np.asarray([s is not None and s == scaf[j] for s in scaf]))],
            "tanimoto_ge_0.4_held_out": lambda j: allj[(allj != j) & (T[j] < 0.4)],
            "tanimoto_ge_0.3_held_out": lambda j: allj[(allj != j) & (T[j] < 0.3)],
        }.items():
            removed = [m - 1 - len(fn(j)) for j in range(m)]
            pks, pcs, rks = run(true_q, fn)
            out[f"E6_{name}"] = {"kprs": summ(pks, rks), "cell_mean": summ(pcs),
                                 "paired": paired(pks, pcs),
                                 "mean_extra_refs_removed": float(np.mean(removed)),
                                 "n_queries_with_removal": int(np.sum(np.asarray(removed) > 0))}
            print("E6", name, out[f"E6_{name}"], flush=True)
    except ImportError as e:
        out["E6_structure_error"] = str(e)

    out["wall_seconds"] = time.time() - t0
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(out, indent=1))
    print("saved", args.out)


if __name__ == "__main__":
    main()
