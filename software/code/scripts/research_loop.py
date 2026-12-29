"""Autonomous research loop: run experiment batches and log results.

Each batch appends JSON lines to results/experiments_log.jsonl so the loop
can be re-run incrementally.
"""
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from kprs.nw import evaluate_lodo, predict_lodo  # noqa: E402
from kprs.kernels import median_bandwidth, rbf_cosine_kernel  # noqa: E402
from kprs.metrics import bootstrap_ci, paired_wilcoxon, spearman  # noqa: E402

LOG = Path("results/experiments_log.jsonl")


def log(entry: dict):
    LOG.parent.mkdir(parents=True, exist_ok=True)
    entry["ts"] = time.strftime("%Y-%m-%d %H:%M:%S")
    with LOG.open("a") as f:
        f.write(json.dumps(entry) + "\n")
    print(json.dumps(entry, indent=None)[:200])


def load_data():
    d = np.load("data/processed/gdsc2_subset.npz", allow_pickle=True)
    Zc = np.load("embeddings/cell_scgpt_v2.npy")
    Zd = np.load("embeddings/drug_chemberta.npy")
    return d["R"], d["mask"], Zc, Zd


def pathway_prior(data, eps):
    import pandas as pd
    comp = pd.read_csv("data/raw/gdsc/screened_compounds_rel_8.5.csv")
    comp["DRUG_ID"] = pd.to_numeric(comp["DRUG_ID"], errors="coerce")
    pw = dict(zip(comp["DRUG_ID"], comp["TARGET_PATHWAY"].fillna("Unknown")))
    pws = [pw.get(int(i), "Unknown") for i in data["drug_ids"]]
    P = np.array([[1.0 if pws[i] == pws[j] else 0.0
                   for j in range(len(pws))] for i in range(len(pws))])
    return P


def batch_synthetic():
    from kprs.synthetic import make_cold_start_task, run_benchmark
    for gap in [0.1, 0.3, 0.6, 1.0]:
        for seed in range(5):
            task = make_cold_start_task(n_cells=80, n_drugs=40, test_drugs=8,
                                        novelty_gap=gap, noise=0.2,
                                        lengthscale=0.3, seed=seed)
            r = run_benchmark(task)
            log({"batch": "synthetic", "gap": gap, "seed": seed, **r})


def batch_pathway_eps():
    R, mask, Zc, Zd = load_data()
    d = np.load("data/processed/gdsc2_subset.npz", allow_pickle=True)
    P = pathway_prior(d, 0)
    for eps in [0.0, 0.01, 0.05, 0.1, 0.25, 0.5, 1.0]:
        preds, sigmas = predict_lodo(Zc, Zd, R, mask, drug_prior=P, eps=eps)
        res = evaluate_lodo(R, mask, preds)
        log({"batch": "pathway_eps", "eps": eps, "mean_pcc": res.mean_pcc,
             "median_pcc": res.median_pcc, "sigma_drug": res.sigma_drug})


def batch_bandwidth_scale():
    R, mask, Zc, Zd = load_data()
    d = np.load("data/processed/gdsc2_subset.npz", allow_pickle=True)
    P = pathway_prior(d, 0)
    sc0, sd0 = median_bandwidth(Zc), median_bandwidth(Zd)
    for mult in [0.1, 0.3, 0.5, 0.7, 1.0, 1.5, 2.0, 5.0]:
        sigmas = (sc0 * mult, sd0 * mult)
        preds, _ = predict_lodo(Zc, Zd, R, mask, sigmas=sigmas,
                                drug_prior=P, eps=0.05)
        res = evaluate_lodo(R, mask, preds)
        log({"batch": "bandwidth_scale", "mult": mult,
             "mean_pcc": res.mean_pcc, "sigma_drug": res.sigma_drug})


def batch_ablations():
    R, mask, Zc, Zd = load_data()
    d = np.load("data/processed/gdsc2_subset.npz", allow_pickle=True)
    P = pathway_prior(d, 0)

    # A: full (pathway eps=0.05)
    preds, sigmas = predict_lodo(Zc, Zd, R, mask, drug_prior=P, eps=0.05)
    log({"batch": "ablation", "variant": "A_full", **summary(R, mask, preds)})

    # B: no pathway prior (chemistry only)
    preds, _ = predict_lodo(Zc, Zd, R, mask)
    log({"batch": "ablation", "variant": "B_no_pathway",
         **summary(R, mask, preds)})

    # C: ECFP4 drug features (Morgan fingerprints, 2048-bit)
    from rdkit import Chem
    from rdkit.Chem import AllChem
    names = [str(s) for s in d["drug_names"]]
    smiles = [str(s) for s in np.load("data/processed/drug_smiles_final.npy",
                                      allow_pickle=True)]
    fps = []
    for s in smiles:
        mol = Chem.MolFromSmiles(s) if s else None
        fp = (AllChem.GetMorganFingerprintAsBitVect(mol, 2, nBits=2048)
              if mol else np.zeros(2048, dtype=int))
        arr = np.zeros(2048)
        if mol:
            from rdkit.DataStructs import ConvertToNumpyArray
            ConvertToNumpyArray(fp, arr)
        fps.append(arr)
    Zecfp = np.array(fps, dtype=np.float64)
    Zecfp = Zecfp / np.maximum(np.linalg.norm(Zecfp, axis=1, keepdims=True),
                               1e-12)
    preds, _ = predict_lodo(Zc, Zecfp, R, mask, drug_prior=P, eps=0.05)
    log({"batch": "ablation", "variant": "C_ECFP4", **summary(R, mask, preds)})

    # D: no per-drug centering (use raw NW without centering)
    preds = predict_lodo_no_centering(Zc, Zd, R, mask, drug_prior=P, eps=0.05)
    log({"batch": "ablation", "variant": "D_no_centering",
         **summary(R, mask, preds)})

    # E: random cell embeddings (destroy cell signal)
    rng = np.random.default_rng(0)
    Zrand = rng.normal(size=Zc.shape)
    Zrand /= np.linalg.norm(Zrand, axis=1, keepdims=True)
    preds, _ = predict_lodo(Zrand, Zd, R, mask, drug_prior=P, eps=0.05)
    log({"batch": "ablation", "variant": "E_random_cells",
         **summary(R, mask, preds)})

    # F: random drug embeddings (destroy drug signal)
    Zrand_d = rng.normal(size=Zd.shape)
    Zrand_d /= np.linalg.norm(Zrand_d, axis=1, keepdims=True)
    preds, _ = predict_lodo(Zc, Zrand_d, R, mask, drug_prior=P, eps=0.05)
    log({"batch": "ablation", "variant": "F_random_drugs",
         **summary(R, mask, preds)})


def predict_lodo_no_centering(Zc, Zd, R, mask, drug_prior=None, eps=0.05,
                              rng=0):
    n, m = R.shape
    preds = np.full((n, m), np.nan)
    sigma_c = median_bandwidth(Zc, rng=rng)
    if drug_prior is not None:
        prior = drug_prior + eps * (1 - drug_prior)
    for j in range(m):
        other = np.arange(m) != j
        sigma_d = median_bandwidth(Zd[other], rng=rng)
        w = rbf_cosine_kernel(Zd[j:j + 1], Zd[other], sigma_d).ravel()
        if drug_prior is not None:
            w = w * prior[j][other]
        Kc = rbf_cosine_kernel(Zc, Zc, sigma_c)
        num = Kc @ (R[:, other] * mask[:, other]) @ w
        den = Kc @ mask[:, other] @ w
        preds[:, j] = np.divide(num, den, out=np.zeros(n), where=den > 0)
    return preds


def summary(R, mask, preds):
    res = evaluate_lodo(R, mask, preds)
    ci = bootstrap_ci(res.per_drug_pcc, seed=0)
    return {"mean_pcc": res.mean_pcc, "ci_lo": ci[0], "ci_hi": ci[1],
            "median_pcc": res.median_pcc, "rmse": res.rmse,
            "sigma_drug": res.sigma_drug}


def batch_stats():
    """Paired Wilcoxon between K-PRS v3 and key baselines (per-drug PCC)."""
    d = np.load("data/processed/gdsc2_subset.npz", allow_pickle=True)
    R, mask = d["R"], d["mask"]
    Zc = np.load("embeddings/cell_scgpt_v2.npy")
    Zd = np.load("embeddings/drug_chemberta.npy")
    P = pathway_prior(d, 0)
    preds_kprs, _ = predict_lodo(Zc, Zd, R, mask, drug_prior=P, eps=0.05)
    from kprs.baselines import (baseline_cell_mean, baseline_drug_knn,
                                baseline_trained_head)
    from kprs.metrics import per_drug_metrics
    base_preds = {
        "cell_mean": baseline_cell_mean(R, mask),
        "drug_knn": baseline_drug_knn(Zd, R, mask, k=20)[0],
    }
    kprs_pcc = per_drug_metrics(R, mask, preds_kprs)
    for name, bp in base_preds.items():
        bp_pcc = per_drug_metrics(R, mask, bp)
        w = paired_wilcoxon(kprs_pcc, bp_pcc)
        log({"batch": "stats", "vs": name, "kprs_mean": float(np.nanmean(kprs_pcc)),
             "base_mean": float(np.nanmean(bp_pcc)), **w})


if __name__ == "__main__":
    which = sys.argv[1:] or ["all"]
    if "synthetic" in which or "all" in which:
        batch_synthetic()
    if "eps" in which or "all" in which:
        batch_pathway_eps()
    if "bandwidth" in which or "all" in which:
        batch_bandwidth_scale()
    if "ablation" in which or "all" in which:
        batch_ablations()
    if "stats" in which or "all" in which:
        batch_stats()
