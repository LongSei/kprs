"""Baseline experiments on GDSCv2 (identical frozen embeddings, LODO).

- trained-head controls (ridge / MLP on concatenated frozen embeddings)
- zero-training dyadic baselines (drug kNN, two-way kNN, kernel ridge)

Usage:
    python scripts/run_baselines.py \
        --data data/processed/gdsc2.npz \
        --cell-embeddings embeddings/cell_scgpt.npy \
        --drug-embeddings embeddings/drug_chemberta.npy \
        --out results/baselines.json
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from kprs.baselines import (baseline_cell_mean, baseline_drug_knn,  # noqa: E402
                            baseline_kernel_ridge, baseline_trained_head,
                            baseline_two_way_knn)
from kprs.nw import evaluate_lodo, predict_lodo  # noqa: E402
from kprs.metrics import bootstrap_ci  # noqa: E402


def summarize(name, R, mask, preds):
    res = evaluate_lodo(R, mask, preds)
    ci = bootstrap_ci(res.per_drug_pcc, seed=0)
    print(f"{name:28s} PCC={res.mean_pcc:.4f} "
          f"[{ci[0]:.4f},{ci[1]:.4f}] rmse={res.rmse:.3f} "
          f"sigma_drug={res.sigma_drug:.4f}")
    return {"mean_pcc": res.mean_pcc, "ci95": list(ci),
            "rmse": res.rmse, "sigma_drug": res.sigma_drug,
            "median_pcc": res.median_pcc,
            "per_drug_pcc": res.per_drug_pcc.tolist()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--cell-embeddings", required=True)
    ap.add_argument("--drug-embeddings", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--skip-mlp", action="store_true")
    args = ap.parse_args()

    d = np.load(args.data, allow_pickle=True)
    R, mask = d["R"], d["mask"]
    Zc = np.load(args.cell_embeddings)
    Zd = np.load(args.drug_embeddings)

    results = {}

    preds = baseline_cell_mean(R, mask)
    results["cell_mean_only"] = summarize("Cell-mean only", R, mask, preds)

    t0 = time.time()
    preds_nw, sigmas = predict_lodo(Zc, Zd, R, mask)
    results["KPRS_NW"] = summarize("KPRS (NW)", R, mask, preds_nw)
    print(f"  ({time.time()-t0:.0f}s)")

    t0 = time.time()
    preds = baseline_trained_head(Zc, Zd, R, mask, model="ridge", alpha=1.0)
    results["trained_head_ridge"] = summarize("Trained head (ridge)", R, mask, preds)
    print(f"  ({time.time()-t0:.0f}s)")

    if not args.skip_mlp:
        t0 = time.time()
        preds = baseline_trained_head(Zc, Zd, R, mask, model="mlp",
                                      alpha=0.001, hidden=(512, 256),
                                      max_iter=300)
        results["trained_head_mlp"] = summarize("Trained head (MLP)", R, mask, preds)
        print(f"  ({time.time()-t0:.0f}s)")

    t0 = time.time()
    preds, _ = baseline_drug_knn(Zd, R, mask, k=20)
    results["drug_knn"] = summarize("Drug-only kNN", R, mask, preds)
    print(f"  ({time.time()-t0:.0f}s)")

    t0 = time.time()
    preds = baseline_two_way_knn(Zc, Zd, R, mask, k=20)
    results["two_way_knn"] = summarize("Two-way kNN", R, mask, preds)
    print(f"  ({time.time()-t0:.0f}s)")

    t0 = time.time()
    preds = baseline_kernel_ridge(Zc, Zd, R, mask, sigmas[0], sigmas[1],
                                  lam=0.01)
    results["kernel_ridge"] = summarize("Kernel ridge (KronRLS)", R, mask, preds)
    print(f"  ({time.time()-t0:.0f}s)")

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(results, indent=2))
    print("saved", args.out)


if __name__ == "__main__":
    main()
