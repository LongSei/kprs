"""Generate paper figures from the 941-cell results."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def main():
    plt.rcParams.update({"font.size": 9, "font.family": "DejaVu Sans"})
    main = json.load(open("results/main_result_full.json"))
    baselines = json.load(open("results/baselines_full.json"))
    novelty = json.load(open("results/novelty_curves.json"))

    methods = [
        ("K-PRS v5\n(zero-training)", main["mean_pcc"]),
        ("Cell-mean\n(trivial)", baselines["cell_mean_only"]["mean_pcc"]),
        ("Kernel ridge", baselines["kernel_ridge"]["mean_pcc"]),
        ("Drug k-NN", baselines["drug_knn"]["mean_pcc"]),
        ("Two-way k-NN", baselines["two_way_knn"]["mean_pcc"]),
        ("Trained head\n(ridge)", baselines["trained_head_ridge"]["mean_pcc"]),
        ("MolFormer + scGPT\n(reported)", 0.447),
    ]
    fig, ax = plt.subplots(figsize=(5.6, 3.0))
    colors = ["#1b9e77"] + ["#999999"] * (len(methods) - 1)
    y = [m[1] for m in methods][::-1]
    labels = [m[0] for m in methods][::-1]
    colors = colors[::-1]
    bars = ax.barh(labels, y, color=colors)
    ax.bar_label(bars, fmt="%.3f", padding=2, fontsize=8)
    ax.set_xlabel("Mean per-drug LODO Pearson")
    ax.set_xlim(0, 0.8)
    ax.axvline(0.447, ls="--", lw=1, c="#d95f02", alpha=0.8,
               label="reported distinct protocol")
    ax.set_title("GDSCv2 LODO (941 cell lines x 295 drugs)")
    fig.tight_layout()
    fig.savefig("results/fig_main_results.pdf")
    print("saved results/fig_main_results.pdf")

    # novelty curves
    fig, ax = plt.subplots(figsize=(4.4, 2.8))
    bins = novelty["bins"]
    mids = [(bins[i] + bins[i + 1]) / 2 for i in range(4)]
    for key, label, c in [("kprs", "K-PRS v5", "#1b9e77"),
                          ("cm", "Cell-mean", "#7570b3"),
                          ("head", "Trained head", "#d95f02")]:
        vals = [novelty["per_bin"][str(i)][key] for i in range(4)]
        ax.plot(mids, vals, "-o", label=label, color=c, lw=1.6, ms=4)
    ax.set_xlabel("Drug novelty (1 - max cosine to training)")
    ax.set_ylabel("Mean per-drug PCC")
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig("results/fig_novelty.pdf")
    print("saved results/fig_novelty.pdf")


if __name__ == "__main__":
    main()
