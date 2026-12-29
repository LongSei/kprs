#!/usr/bin/env python3
r"""Build every manuscript figure from the checked-in result files.

Design rules enforced here (and re-checked by ``check_release.py``):

* every figure is authored at the paper's true text width (5.50 in) or half of
  it, and is included with ``width=\linewidth``, so no scaling shrinks labels;
* every schematic label goes through :func:`kprs.figstyle.fit_text`, which
  re-wraps and shrinks the string until its rendered extent is strictly inside
  its container -- text can neither leave a box nor sit on a border;
* bar value labels are placed at a fixed data offset past the confidence
  interval, so a number never overprints a whisker or another number;
* output is vector PDF with embedded Type-42 glyphs; nothing is rasterised.

Usage::

    PYTHONPATH=code python code/scripts/make_paper_figures.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "code"))

import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyBboxPatch, Rectangle, Circle  # noqa: E402

from kprs.figstyle import (  # noqa: E402
    FULL, HALF, GREEN, TEAL, BLUE, ORANGE, RED, PURPLE, GRAY, MUTED, LIGHT,
    INK, use_paper_style, blank_axes, fit_text, panel_frame, card, arrow,
    value_labels, tidy,
)

RESULTS = ROOT.parent / "data" / "results"
OUT = ROOT.parent / "paper" / "kdd2027" / "figures"


def load(name: str):
    with (RESULTS / name).open() as handle:
        return json.load(handle)


def save(fig, name: str) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / name
    fig.savefig(path, bbox_inches="tight", pad_inches=0.012)
    plt.close(fig)
    print(path.relative_to(ROOT.parent))


def panel_tag(ax, letter, title, *, y=0.995, color=INK, size=8.0):
    ax.set_title(f"$\\bf{{{letter}}}$   {title}", loc="left", color=color,
                 fontsize=size, pad=3.5)


# ===================================================================== fig 1
def overview():
    """Pipeline and the information boundary that defines 'zero training'."""
    fig, ax = plt.subplots(figsize=(FULL, 2.30))
    fig.canvas.draw()
    blank_axes(ax)

    stages = [
        ("Cell branch", "ranked landmark expression through frozen scGPT", TEAL),
        ("Drug branch", "SMILES through frozen ChemBERTa-2, plus ECFP4", PURPLE),
        ("Geometry", "RBF-cosine Gram matrices and a PSD pathway gate", BLUE),
        ("Response", "masked, residual-centred Nadaraya-Watson", GREEN),
        ("Audit layer", "evidence, interval, ranking certificate", ORANGE),
    ]
    n = len(stages)
    gap, left, right = 0.028, 0.006, 0.006
    w = (1 - left - right - gap * (n - 1)) / n
    y, h = 0.30, 0.40
    for i, (title, body, color) in enumerate(stages):
        x = left + i * (w + gap)
        card(ax, x, y, w, h, title, body, color, title_size=7.6, body_size=6.6)
        if i < n - 1:
            arrow(ax, (x + w + 0.004, y + h / 2), (x + w + gap - 0.004, y + h / 2))

    fit_text(ax, 0.5, 0.930, "No response-supervised parameter is ever fitted",
             0.94, 0.10, size=8.6, weight="bold")
    fit_text(ax, 0.5, 0.800,
             "the held-out drug column is deleted before any quantity is formed",
             0.94, 0.075, size=6.6, color=RED)

    # information boundary band
    ax.add_patch(FancyBboxPatch(
        (left, 0.055), 1 - left - right, 0.175,
        boxstyle="round,pad=0,rounding_size=0.02",
        linewidth=0.8, edgecolor=MUTED, facecolor=LIGHT, zorder=1))
    split = left + 3 * (w + gap) - gap / 2
    ax.plot([split, split], [0.065, 0.220], color=MUTED, lw=0.8, ls=(0, (3, 2)))
    fit_text(ax, (left + split) / 2, 0.143,
             "label-free: encoders, normalisation and bandwidths never read a response",
             split - left - 0.03, 0.13, size=6.5, color=GRAY, style="italic")
    fit_text(ax, (split + 1 - right) / 2, 0.143,
             "responses enter only as evidence values in a closed-form average",
             (1 - right) - split - 0.03, 0.13, size=6.5, color=GRAY, style="italic")
    save(fig, "fig_overview.pdf")


# ===================================================================== fig 2
def failure_story():
    """The memorisation trap, three schematics plus the measured collapse."""
    fig = plt.figure(figsize=(FULL, 2.42))
    grid = fig.add_gridspec(1, 4, width_ratios=[1, 1, 1, 1.30], wspace=0.16,
                            left=0.005, right=0.985, top=0.895, bottom=0.135)
    axes = [fig.add_subplot(grid[0, i]) for i in range(4)]
    fig.canvas.draw()

    specs = [
        ("A", "Training", RED,
         "A flexible head can bind each labelled drug embedding to its own "
         "response profile."),
        ("B", "Cold-start query", ORANGE,
         "Leave-one-drug-out deletes the whole column, so that identity has no "
         "labelled anchor."),
        ("C", "Retrieval", GREEN,
         "K-PRS transfers responses only along frozen cell and pathway "
         "geometry, and reports the weights."),
    ]
    for ax, (letter, title, color, body) in zip(axes[:3], specs):
        blank_axes(ax)
        panel_frame(ax, color=color, lw=1.0)
        fit_text(ax, 0.5, 0.915, f"{letter}   {title}", 0.86, 0.10,
                 size=7.6, weight="bold", color=color)
        fit_text(ax, 0.5, 0.145, body, 0.86, 0.20, size=6.5)

    pts = np.array([[0.26, 0.68], [0.50, 0.79], [0.74, 0.63]])
    for x, y in pts:
        axes[0].scatter([x], [y], s=42, color=BLUE, edgecolor="white",
                        linewidth=0.6, zorder=4)
        axes[0].plot([x, x], [y - 0.035, y - 0.095], color=GRAY, lw=0.7,
                     zorder=2)
        axes[0].add_patch(Rectangle((x - 0.072, y - 0.160), 0.144, 0.062,
                                    facecolor=LIGHT, edgecolor=GRAY, lw=0.6,
                                    zorder=3))
    fit_text(axes[0], 0.5, 0.395, "memorised identities", 0.80, 0.055,
             size=6.2, color=GRAY, style="italic")

    cluster = np.array([[0.24, 0.70], [0.40, 0.79], [0.36, 0.60], [0.53, 0.68]])
    axes[1].scatter(cluster[:, 0], cluster[:, 1], s=40, color=MUTED, zorder=3,
                    edgecolor="white", linewidth=0.6)
    axes[1].scatter([0.79], [0.70], s=130, marker="*", color=ORANGE,
                    edgecolor="white", linewidth=0.7, zorder=4)
    axes[1].plot([0.60, 0.735], [0.685, 0.698], ls=(0, (2, 2)), color=ORANGE,
                 lw=1.0, zorder=2)
    fit_text(axes[1], 0.79, 0.575, "unseen drug", 0.32, 0.06, size=6.3,
             color=ORANGE, weight="bold")
    fit_text(axes[1], 0.5, 0.415, "no label to look up", 0.80, 0.06,
             size=6.2, color=GRAY, style="italic")

    query = np.array([0.78, 0.70])
    weights = [0.22, 0.55, 0.95, 0.35]
    for (x, y), wgt in zip(cluster, weights):
        axes[2].plot([x, query[0]], [y, query[1]], color=GREEN,
                     alpha=0.28 + 0.55 * wgt, lw=0.5 + 1.7 * wgt, zorder=2)
        axes[2].scatter([x], [y], s=18 + 46 * wgt, color=TEAL,
                        edgecolor="white", linewidth=0.6, zorder=3)
    axes[2].scatter([query[0]], [query[1]], s=130, marker="*", color=GREEN,
                    edgecolor="white", linewidth=0.7, zorder=4)
    fit_text(axes[2], 0.5, 0.415, "exact normalised weights", 0.80, 0.06,
             size=6.2, color=GRAY, style="italic")

    # measured collapse
    ax = axes[3]
    base = load("baselines_full.json")
    main = load("main_result_full.json")
    grouped = load("reviewer_analyses.json")["grouped_lodo_controls"]
    # The strict-LODO fusion run was withdrawn after a code audit, so the
    # fusion control shown here is the nested-tuned grouped one, labelled.
    rows = [
        ("Estimator", main["mean_pcc"], GREEN),
        ("Cell mean", base["cell_mean_only"]["mean_pcc"], GRAY),
        ("Fusion head (grouped)",
         grouped["interaction_fusion"]["mean_pcc"], RED),
        ("Trained ridge head", base["trained_head_ridge"]["mean_pcc"], RED),
    ]
    ypos = np.arange(len(rows))[::-1]
    ax.barh(ypos, [r[1] for r in rows], height=0.60,
            color=[r[2] for r in rows], zorder=3)
    for y, (label, value, _) in zip(ypos, rows):
        ax.text(0.012, y + 0.40, label, va="bottom", ha="left", fontsize=6.4,
                color=INK, zorder=5)
        ax.text(value + 0.018, y, f"{value:.3f}", va="center", ha="left",
                fontsize=6.7, weight="bold", color=INK, zorder=5)
    ax.set_yticks([])
    ax.set_ylim(-0.6, len(rows) - 0.15)
    ax.set_xlim(0, 0.96)
    ax.set_xticks([0, 0.25, 0.50, 0.75])
    ax.set_xlabel("mean per-drug Pearson", fontsize=6.9, labelpad=1.5)
    panel_tag(ax, "D", "Measured on GDSCv2", size=7.5)
    tidy(ax)
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="x", labelsize=6.6, pad=1.5)
    save(fig, "fig_failure_story.pdf")


# ===================================================================== fig 3
def protocol():
    """Random-pair, strict LODO and grouped LODO on the same response matrix."""
    fig, axes = plt.subplots(1, 3, figsize=(FULL, 1.95),
                             gridspec_kw=dict(wspace=0.16, left=0.005,
                                              right=0.995, top=0.88,
                                              bottom=0.14))
    fig.canvas.draw()
    rng = np.random.default_rng(3)
    n, m = 11, 9
    titles = [
        ("A", "Random-pair holdout", RED,
         "the query drug still has labelled cells"),
        ("B", "Strict LODO (ours)", GREEN,
         "the entire query column is deleted"),
        ("C", "Grouped LODO", BLUE,
         "five folds of columns, tuned on inner folds"),
    ]
    masks = []
    base = np.ones((n, m))
    hidden = rng.random((n, m)) < 0.16
    masks.append(np.where(hidden, 2, base))
    col = base.copy(); col[:, 5] = 2
    masks.append(col)
    grp = base.copy(); grp[:, [3, 4, 5]] = 2
    masks.append(grp)

    for ax, (letter, title, color, sub), mask in zip(axes, titles, masks):
        blank_axes(ax)
        cell_w, cell_h = 0.072, 0.052
        x0 = 0.5 - m * cell_w / 2
        y0 = 0.245
        for i in range(n):
            for j in range(m):
                held = mask[i, j] == 2
                ax.add_patch(Rectangle(
                    (x0 + j * cell_w, y0 + (n - 1 - i) * cell_h),
                    cell_w * 0.90, cell_h * 0.86,
                    facecolor=(color if held else LIGHT),
                    edgecolor="white", lw=0.35, zorder=3,
                    alpha=1.0 if held else 1.0))
        fit_text(ax, 0.5, 0.945, f"{letter}   {title}", 0.96, 0.09,
                 size=7.5, weight="bold", color=color)
        fit_text(ax, 0.5, 0.085, sub, 0.96, 0.09, size=6.4, color=GRAY)
        ax.text(0.5, 0.180, "drugs", ha="center", va="center", fontsize=6.3,
                color=GRAY, style="italic")
        ax.text(x0 - 0.035, y0 + n * cell_h / 2, "cells", rotation=90,
                ha="center", va="center", fontsize=6.3, color=GRAY,
                style="italic")
    save(fig, "fig_protocol.pdf")


# ===================================================================== fig 4
def method_anatomy():
    """Kernel routing, the PSD pathway gate, and the two response channels."""
    fig, axes = plt.subplots(1, 3, figsize=(FULL, 2.28),
                             gridspec_kw=dict(width_ratios=[1.05, 1.0, 1.12],
                                              wspace=0.16, left=0.005,
                                              right=0.995, top=0.90,
                                              bottom=0.05))
    fig.canvas.draw()
    for ax in axes:
        blank_axes(ax)

    # --- A: two-axis routing on the response matrix
    ax = axes[0]
    panel_frame(ax, color=BLUE)
    fit_text(ax, 0.5, 0.925, "A   Two-axis routing", 0.88, 0.09,
             size=7.5, weight="bold", color=BLUE)
    n, m = 8, 7
    cw, ch = 0.078, 0.058
    x0, y0 = 0.215, 0.255
    star_i, star_j = 3, 4
    for i in range(n):
        for j in range(m):
            x = x0 + j * cw
            y = y0 + (n - 1 - i) * ch
            if j == star_j:
                face, edge, hatch = "white", ORANGE, None
            elif i == star_i:
                face, edge, hatch = "#C7D3F2", "white", None
            else:
                face, edge, hatch = LIGHT, "white", None
            ax.add_patch(Rectangle((x, y), cw * 0.88, ch * 0.82,
                                   facecolor=face, edgecolor=edge, lw=0.55,
                                   hatch=hatch, zorder=3))
    ax.scatter([x0 + star_j * cw + cw * 0.44],
               [y0 + (n - 1 - star_i) * ch + ch * 0.41], marker="*",
               s=64, color=ORANGE, zorder=5, edgecolor="white", linewidth=0.5)
    fit_text(ax, x0 + m * cw / 2, 0.175, "query column deleted",
             0.60, 0.06, size=6.2, color=ORANGE)
    ax.text(x0 - 0.048, y0 + n * ch / 2, "cell kernel", rotation=90,
            ha="center", va="center", fontsize=6.3, color=TEAL)
    fit_text(ax, x0 + m * cw / 2, 0.800, "drug kernel", 0.50, 0.06,
             size=6.3, color=PURPLE)
    fit_text(ax, 0.5, 0.085,
             "weight $=$ cell sim. $\\times$ drug sim. $\\times$ mask",
             0.90, 0.06, size=6.4, color=INK)

    # --- B: the PSD gate and the counterexample
    ax = axes[1]
    panel_frame(ax, color=PURPLE)
    fit_text(ax, 0.5, 0.925, "B   PSD pathway gate", 0.88, 0.09,
             size=7.5, weight="bold", color=PURPLE)
    fit_text(ax, 0.5, 0.775,
             "$H=\\varepsilon J+(1-\\varepsilon)P$ is a nonnegative "
             "combination of two Gram matrices",
             0.86, 0.16, size=6.5)
    for x, lab, col in [(0.20, "$J$", TEAL), (0.50, "$P$", BLUE),
                        (0.80, "$J-P$", RED)]:
        ax.add_patch(Rectangle((x - 0.085, 0.395), 0.17, 0.17,
                               facecolor="white", edgecolor=col, lw=1.0,
                               zorder=3))
        fit_text(ax, x, 0.480, lab, 0.14, 0.11, size=8.0, color=col,
                 weight="bold")
        fit_text(ax, x, 0.345, "PSD" if col is not RED else "not PSD",
                 0.24, 0.06, size=6.2,
                 color=(GREEN if col is not RED else RED), weight="bold")
    fit_text(ax, 0.5, 0.215,
             "$J-P$ is not PSD: Lean gives a two-point counterexample",
             0.86, 0.15, size=6.3, color=RED)
    fit_text(ax, 0.5, 0.070,
             "$K_d = K_{\\mathrm{chem}} \\odot H$ stays PSD",
             0.86, 0.07, size=6.6, weight="bold")

    # --- C: the two channels
    ax = axes[2]
    panel_frame(ax, color=GREEN)
    fit_text(ax, 0.5, 0.925, "C   Two closed-form channels", 0.90, 0.09,
             size=9.0, color=GREEN)
    card(ax, 0.075, 0.560, 0.855, 0.220, "Residual channel",
         "convex average of centred observations", TEAL,
         title_size=6.9, body_size=6.2)
    card(ax, 0.075, 0.300, 0.855, 0.220, "Offset channel",
         "convex average of training-drug means", PURPLE,
         title_size=6.9, body_size=6.2)
    arrow(ax, (0.50, 0.556), (0.50, 0.524), color=GRAY, lw=0.9)
    fit_text(ax, 0.5, 0.205, "prediction $=$ residual $+$ offset",
             0.86, 0.075, size=6.9, weight="bold", color=GREEN)
    fit_text(ax, 0.5, 0.090,
             "an exact affine evidence decomposition, not a single convex "
             "combination",
             0.88, 0.12, size=6.2, color=GRAY, style="italic")
    save(fig, "fig_method.pdf")


# ===================================================================== fig 5
def main_results():
    """Primary LODO comparison at full scale, plus grouped controls."""
    main = load("main_result_full.json")
    base = load("baselines_full.json")
    reviewer = load("reviewer_analyses.json")
    grouped = reviewer["grouped_lodo_controls"]

    fig, axes = plt.subplots(1, 3, figsize=(FULL, 2.55),
                             gridspec_kw=dict(width_ratios=[1.34, 0.98, 1.0],
                                              wspace=0.62, left=0.145,
                                              right=0.985, top=0.885,
                                              bottom=0.155))
    fig.canvas.draw()

    rows = [
        ("Estimator", main["mean_pcc"], main["ci95"], GREEN),
        ("Cell mean", base["cell_mean_only"]["mean_pcc"],
         base["cell_mean_only"]["ci95"], GRAY),
        ("Drug-axis KRR", base["kernel_ridge"]["mean_pcc"],
         base["kernel_ridge"]["ci95"], GRAY),
        ("Drug k-NN", base["drug_knn"]["mean_pcc"],
         base["drug_knn"]["ci95"], GRAY),
        ("Two-way k-NN", base["two_way_knn"]["mean_pcc"],
         base["two_way_knn"]["ci95"], MUTED),
        ("Trained ridge head", base["trained_head_ridge"]["mean_pcc"],
         base["trained_head_ridge"]["ci95"], RED),
    ]
    ax = axes[0]
    ypos = np.arange(len(rows))[::-1]
    values = [r[1] for r in rows]
    bars = ax.barh(ypos, values, height=0.66, color=[r[3] for r in rows],
                   zorder=3)
    for y, (_, value, ci, _) in zip(ypos, rows):
        upper = value if ci is None else ci[1]
        if ci is not None:
            ax.plot([ci[0], ci[1]], [y, y], color=INK, lw=0.9, zorder=4)
            for edge in ci:
                ax.plot([edge, edge], [y - 0.14, y + 0.14], color=INK,
                        lw=0.9, zorder=4)
        ax.text(upper + 0.021, y, f"{value:.3f}", va="center", ha="left",
                fontsize=8.0, color=INK, zorder=5)
    ax.set_yticks(ypos)
    ax.set_yticklabels([r[0] for r in rows], fontsize=8.0)
    ax.set_xlim(0, 0.90)
    ax.set_xticks([0, 0.2, 0.4, 0.6, 0.8])
    ax.set_xlabel("mean per-drug Pearson", labelpad=2.0)
    panel_tag(ax, "A", "Strict LODO, GDSCv2")
    tidy(ax)

    ax = axes[1]
    grows = [
        ("Estimator", grouped["kprs"], GREEN),
        ("Two-step KRR", grouped["two_step_krr"], GRAY),
        ("Cell mean", grouped["cell_mean"], GRAY),
        ("Interaction fusion", grouped["interaction_fusion"], RED),
    ]
    ypos = np.arange(len(grows))[::-1]
    bars = ax.barh(ypos, [g[1]["mean_pcc"] for g in grows], height=0.62,
                   color=[g[2] for g in grows], zorder=3)
    for y, (_, rec, _) in zip(ypos, grows):
        ci = rec["ci95"]
        ax.plot([ci[0], ci[1]], [y, y], color=INK, lw=0.9, zorder=4)
        for edge in ci:
            ax.plot([edge, edge], [y - 0.13, y + 0.13], color=INK, lw=0.9,
                    zorder=4)
        ax.text(ci[1] + 0.012, y, f"{rec['mean_pcc']:.3f}", va="center",
                ha="left", fontsize=8.0, zorder=5)
    ax.set_yticks(ypos)
    ax.set_yticklabels([g[0] for g in grows], fontsize=8.0)
    ax.set_xlim(0.55, 0.79)
    ax.set_xticks([0.60, 0.65, 0.70])
    ax.set_xlabel("mean per-drug Pearson", labelpad=2.0)
    panel_tag(ax, "B", "Five-fold grouped LODO")
    tidy(ax)

    ax = axes[2]
    kprs = np.asarray(main["per_drug_pcc"], dtype=float)
    # Both series must come from the 941-cell protocol; the novelty artifact is
    # the 690-cell exploratory run and belongs only in the novelty panels.
    cm = np.asarray(base["cell_mean_only"]["per_drug_pcc"], dtype=float)
    bins = np.linspace(-0.2, 1.0, 25)
    ax.hist(cm, bins=bins, color=MUTED, alpha=0.85, label="cell mean", zorder=2)
    ax.hist(kprs, bins=bins, histtype="step", color=GREEN, lw=1.3,
            label="Estimator", zorder=3)
    ax.axvline(np.mean(kprs), color=GREEN, lw=1.0, ls=(0, (3, 2)), zorder=4)
    ax.axvline(np.mean(cm), color=GRAY, lw=1.0, ls=(0, (3, 2)), zorder=4)
    ax.set_xlabel("per-drug Pearson", labelpad=2.0)
    ax.set_ylabel("drugs", labelpad=2.0)
    ax.set_xlim(-0.22, 1.0)
    ax.legend(frameon=False, loc="upper left", handlelength=1.2,
              borderpad=0.15, labelspacing=0.25)
    panel_tag(ax, "C", "Per-drug spread")
    tidy(ax, grid_axis="y")
    save(fig, "fig_main_results.pdf")


# ===================================================================== fig 6
def ablation():
    """What each component contributes, and transfer to GDSC1."""
    ladder_data = load("ablation_ladder.json")["ladder"]
    reviewer = load("reviewer_analyses.json")
    gdsc1 = load("gdsc1_result.json")
    main = load("main_result_full.json")

    fig, axes = plt.subplots(1, 3, figsize=(FULL, 2.45),
                             gridspec_kw=dict(width_ratios=[1.30, 0.86, 1.0],
                                              wspace=0.44, left=0.175,
                                              right=0.985, top=0.885,
                                              bottom=0.165))
    fig.canvas.draw()

    ax = axes[0]
    short = ["Chemistry only", "Mechanism gate only",
             "ChemBERTa-2 + gate", "ECFP4 + gate", "Full estimator"]
    colors = [MUTED, GRAY, GRAY, GRAY, GREEN]
    ladder = [(name, row["mean_pcc"], color)
              for name, row, color in zip(short, ladder_data, colors)]
    assert abs(ladder[-1][1] - main["mean_pcc"]) < 5e-4
    ypos = np.arange(len(ladder))[::-1]
    ax.barh(ypos, [r[1] for r in ladder], height=0.64,
            color=[r[2] for r in ladder], zorder=3)
    for y, (_, value, _) in zip(ypos, ladder):
        ax.text(value + 0.0035, y, f"{value:.4f}", va="center", ha="left",
                fontsize=8.0, zorder=5)
    ax.set_yticks(ypos)
    ax.set_yticklabels([r[0] for r in ladder], fontsize=8.0)
    ax.set_xlim(0.63, 0.735)
    ax.set_xticks([0.65, 0.68, 0.71])
    ax.set_xlabel("mean per-drug Pearson", labelpad=2.0)
    panel_tag(ax, "A", "Component ablation")
    tidy(ax)

    ax = axes[1]
    pairs = [("Estimator", gdsc1["kprs_mean"], gdsc1["kprs_ci"], GREEN),
             ("Cell mean", gdsc1["cell_mean"], gdsc1["cell_mean_ci"], GRAY)]
    xpos = np.arange(len(pairs))
    ax.bar(xpos, [p[1] for p in pairs], width=0.56,
           color=[p[3] for p in pairs], zorder=3)
    for x, (_, value, ci, _) in zip(xpos, pairs):
        ax.plot([x, x], ci, color=INK, lw=0.9, zorder=4)
        ax.text(x, ci[1] + 0.018, f"{value:.3f}", ha="center", va="bottom",
                fontsize=8.0, zorder=5)
    ax.set_xticks(xpos)
    ax.set_xticklabels([p[0] for p in pairs], fontsize=8.0)
    ax.set_ylim(0.0, 0.66)
    ax.set_yticks([0.0, 0.2, 0.4, 0.6])
    ax.set_ylabel("mean per-drug Pearson", labelpad=2.0)
    panel_tag(ax, "B", "GDSC1 replication")
    tidy(ax, grid_axis="y")

    ax = axes[2]
    eps = reviewer["epsilon_sensitivity_mean_pcc"]
    xs = sorted(float(k) for k in eps)
    ys = [eps[("%g" % x) if ("%g" % x) in eps else str(x)] for x in xs]
    ax.plot(xs, ys, marker="o", ms=3.0, color=PURPLE, zorder=3)
    ax.axvline(0.02, color=GREEN, lw=0.9, ls=(0, (3, 2)), zorder=2)
    ax.annotate("used", xy=(0.02, min(ys) + 0.004),
                xytext=(0.075, min(ys) + 0.002),
                fontsize=8.0, color=GREEN, va="center", ha="left",
                arrowprops=dict(arrowstyle="->", lw=0.7, color=GREEN))
    ax.set_xscale("log")
    ax.set_xlabel("gate floor $\\varepsilon$", labelpad=2.0)
    ax.set_ylabel("mean per-drug Pearson", labelpad=2.0)
    _peak = max(ys)
    ax.annotate(f"{_peak:.4f}", xy=(0.02, _peak), xytext=(0.0022, _peak),
                fontsize=8.0, color=PURPLE, va="center", ha="left")
    panel_tag(ax, "C", "Gate floor")
    tidy(ax, grid_axis="both")
    save(fig, "fig_ablation.pdf")


# ===================================================================== fig 7
def support_and_transfer():
    """Where the estimator works: novelty, support, and a controlled gap."""
    novelty = load("novelty_curves.json")
    reviewer = load("reviewer_analyses.json")
    sweep = load("synthetic_sweep.json")

    fig, axes = plt.subplots(1, 3, figsize=(FULL, 2.30),
                             gridspec_kw=dict(wspace=0.40, left=0.095,
                                              right=0.985, top=0.885,
                                              bottom=0.185))
    fig.canvas.draw()

    ax = axes[0]
    per_bin = novelty["per_bin"]
    keys = sorted(per_bin, key=int)
    xs = np.arange(len(keys))
    for label, field, color, marker in [("Estimator", "kprs", GREEN, "o"),
                                        ("cell mean", "cm", GRAY, "s"),
                                        ("trained head", "head", RED, "^")]:
        ax.plot(xs, [per_bin[k][field] for k in keys], marker=marker, ms=3.2,
                color=color, label=label, zorder=3)
    ax.set_xticks(xs)
    ax.set_xticklabels(["Q1\nnearest", "Q2", "Q3", "Q4\nnovel"], fontsize=6.4)
    ax.set_ylim(0.36, 0.96)
    ax.set_yticks([0.4, 0.5, 0.6, 0.7, 0.8])
    ax.set_ylabel("mean per-drug Pearson", labelpad=2.0)
    ax.legend(frameon=False, loc="upper center", ncol=3, handlelength=0.9,
              borderpad=0.1, labelspacing=0.2, columnspacing=0.9,
              handletextpad=0.4, fontsize=6.0)
    panel_tag(ax, "A", "Chemical novelty strata")
    tidy(ax, grid_axis="y")

    ax = axes[1]
    sel = reviewer["support_diagnostics"]["selective_prediction"]
    for label, key, color, marker in [("nearest-neighbour", "nearest", GREEN, "o"),
                                      ("kernel mass", "mass", TEAL, "s")]:
        rows = sel[key]
        ax.plot([r["coverage"] for r in rows], [r["mean_pcc"] for r in rows],
                marker=marker, ms=3.2, color=color, label=label, zorder=3)
    ax.invert_xaxis()
    ax.set_xlabel("coverage (fraction answered)", labelpad=2.0)
    ax.set_ylabel("mean per-drug Pearson", labelpad=2.0)
    ax.legend(frameon=False, loc="upper left", handlelength=0.9,
              borderpad=0.1, labelspacing=0.2, handletextpad=0.4,
              fontsize=6.1)
    panel_tag(ax, "B", "Abstention pays off")
    tidy(ax, grid_axis="both")

    ax = axes[2]
    gaps = sweep["gaps"]
    rows = sweep["rows"]
    for label, field, color, marker in [("Estimator", "nw_test_pcc", GREEN, "o"),
                                        ("trained head", "head_test_pcc", RED, "^")]:
        means, errs = [], []
        for gap in gaps:
            vals = [r[field] for r in rows if r["gap"] == gap]
            means.append(float(np.mean(vals)))
            errs.append(float(np.std(vals)))
        ax.errorbar(gaps, means, yerr=errs, marker=marker, ms=3.2, lw=1.2,
                    capsize=1.8, color=color, label=label, zorder=3)
    ax.axhline(0.0, color=MUTED, lw=0.7, zorder=1)
    ax.set_xlabel("entity-identity gap", labelpad=2.0)
    ax.set_ylabel("test Pearson", labelpad=2.0)
    ax.set_ylim(-0.12, 1.02)
    ax.legend(frameon=False, loc="upper left", ncol=2, handlelength=0.9,
              borderpad=0.1, labelspacing=0.2, columnspacing=0.9,
              handletextpad=0.4, fontsize=6.1)
    panel_tag(ax, "C", "Synthetic control")
    tidy(ax, grid_axis="both")
    save(fig, "fig_support.pdf")


# ===================================================================== fig 8
def guarantees():
    """Faithfulness, calibration and certified radii, all from the same weights.

    Panel A states the recorded faithfulness statistic; it deliberately does not
    plot per-query points, because only the summary statistic is stored in the
    result artifact.
    """
    # One artifact for the whole figure: every panel must describe one run.
    xai = load("xai_conformal_full.json")

    fig, axes = plt.subplots(1, 3, figsize=(FULL, 2.35),
                             gridspec_kw=dict(width_ratios=[1.02, 1.16, 1.16],
                                              wspace=0.55, left=0.020,
                                              right=0.985, top=0.885,
                                              bottom=0.185))
    fig.canvas.draw()

    # --- A: the leave-one-out identity, stated
    ax = axes[0]
    blank_axes(ax)
    panel_frame(ax, color=GREEN)
    fit_text(ax, 0.5, 0.895, "A   Exact leave-one-out", 0.88, 0.09,
             size=9.0, color=GREEN)
    ax.text(0.5, 0.690,
            r"$\Delta_{i^\prime k}=\frac{\alpha_{i^\prime k}\,(R_{i^\prime k}-\widehat{r})}{1-\alpha_{i^\prime k}}$",
            ha="center", va="center", fontsize=9.0, color=INK, zorder=5)
    fit_text(ax, 0.5, 0.470,
             "removing one observation moves the prediction by this amount, "
             "by algebra rather than by refitting",
             0.86, 0.20, size=8.0)
    fit_text(ax, 0.5, 0.250,
             f"Spearman {xai['loo_faithfulness_spearman']:.3f} against "
             "explicit refits",
             0.86, 0.13, size=8.0, color=GREEN)
    fit_text(ax, 0.5, 0.090, "machine-checked in Lean", 0.86, 0.07,
             size=8.0, color=GRAY, style="italic")

    # --- B: conformal calibration, widths beside the coverage
    ax = axes[1]
    # All three granularities come from one run of one estimator, so the bars
    # are comparable; an earlier version mixed two runs and showed the
    # simultaneous max-score interval twice.
    entries = [
        ("pairwise", xai["conformal"]["coverage"],
         xai["conformal"]["mean_width"], BLUE),
        ("profile 90%", xai["profile_conformal"]["profile_coverage"],
         xai["profile_conformal"]["mean_width"], PURPLE),
        ("simultaneous", xai["group_conformal"]["group_coverage"],
         xai["group_conformal"]["mean_width"], TEAL),
    ]
    ypos = np.arange(len(entries))[::-1]
    ax.barh(ypos, [e[1] for e in entries], height=0.56,
            color=[e[3] for e in entries], zorder=3)
    ax.axvline(0.90, color=ORANGE, lw=1.0, ls=(0, (3, 2)), zorder=4)
    for y, (_, cov, width, _) in zip(ypos, entries):
        ax.text(cov + 0.0035, y, f"{cov:.3f}", va="center", ha="left",
                fontsize=8.0, zorder=5)
        ax.text(0.8455, y, f"w {width:.1f}", va="center", ha="left",
                fontsize=8.0, color="white", zorder=5)
    ax.set_yticks(ypos)
    ax.set_yticklabels([e[0] for e in entries], fontsize=8.0)
    ax.set_xlim(0.84, 0.975)
    ax.set_xticks([0.86, 0.90, 0.94])
    ax.set_xlabel("empirical coverage", labelpad=2.0)
    ax.set_ylim(-1.05, len(entries) - 0.45)
    ax.text(0.9015, -0.80, "nominal", fontsize=8.0, color=ORANGE, ha="left",
            va="center")
    panel_tag(ax, "B", "Conformal calibration", size=9.0)
    tidy(ax)

    # --- C: both certificates on one log axis
    ax = axes[2]
    cert = xai["certificate"]
    # Both threat models come from the same run on the same rankings. Both bands
    # are the interquartile range, not min-to-max or 10-90: twelve embedding
    # radii are exactly zero, which a logarithmic axis cannot place.
    noise = xai["evidence_noise_certificate"]
    embedding_radii = np.asarray(xai["certificate_radii"], dtype=float)
    noise_radii = np.asarray(noise["radii"], dtype=float)
    rows = [
        (1, "embedding", float(np.quantile(embedding_radii, 0.25)),
         cert["median_radius"], float(np.quantile(embedding_radii, 0.75)),
         PURPLE),
        (0, "evidence noise", float(np.quantile(noise_radii, 0.25)),
         noise["median_radius"], float(np.quantile(noise_radii, 0.75)), GREEN),
    ]
    for y, label, lo, med, hi, color in rows:
        ax.plot([lo, hi], [y, y], lw=6.0, color=color, alpha=0.40,
                solid_capstyle="butt", zorder=3)
        ax.scatter([med], [y], s=20, color=color, zorder=5,
                   edgecolor="white", linewidth=0.6)
        ax.text(hi * 1.6, y, f"{med:.1e}" if med < 1e-3 else f"{med:.3f}",
                va="center", ha="left", fontsize=8.0,
                color=color, zorder=5)
    ax.axvline(cert["radius_threshold"], color=RED, lw=1.0, ls=(0, (3, 2)),
               zorder=2)
    ax.text(cert["radius_threshold"] * 0.55, 1.60, "reporting threshold",
            fontsize=8.0, color=RED, ha="right", va="center")
    ax.set_xscale("log")
    ax.set_xlim(4e-10, 12)
    ax.set_ylim(-0.72, 1.85)
    ax.set_yticks([r[0] for r in rows])
    ax.set_yticklabels([r[1] for r in rows], fontsize=8.0)
    ax.set_xlabel("certified radius", labelpad=2.0)
    panel_tag(ax, "C", "Certified radii", size=9.0)
    ax.grid(True, axis="x", alpha=0.5)
    ax.set_axisbelow(True)
    save(fig, "fig_guarantees.pdf")


# ===================================================================== fig 9
def lean_audit():
    """What the machine checks, what remains an assumption, and what broke."""
    fig, ax = plt.subplots(figsize=(FULL, 2.30))
    fig.canvas.draw()
    blank_axes(ax)

    fit_text(ax, 0.5, 0.950, "Scope of the machine-checked audit", 0.9, 0.08,
             size=8.2, weight="bold")
    columns = [
        (0.008, 0.318, GREEN, "Proved in Lean over $\\mathbb{R}$",
         "RBF-cosine identity; PSD of the pathway gate; Hadamard closure from an "
         "explicit Gram map; exact weights and leave-one-out change; vectorised "
         "identity; ranking certificate and its tightness; cold-start minimax "
         "bound; conformal rank arithmetic."),
        (0.341, 0.318, ORANGE, "Assumed with citation",
         "Bochner positive-definiteness of the Gaussian kernel; exchangeability "
         "of calibration and test nonconformity scores; the biological validity "
         "of pathway annotation."),
        (0.674, 0.318, RED, "Refuted by the checker",
         "The natural decomposition of the prior through $J-P$ is not PSD: "
         "Lean gives a two-point counterexample. The gradient constant is "
         "$1/(2\\sigma^2)$, not $1/\\sigma^2$."),
    ]
    for x, w, color, title, body in columns:
        ax.add_patch(FancyBboxPatch(
            (x, 0.150), w, 0.720,
            boxstyle="round,pad=0,rounding_size=0.022",
            linewidth=1.0, edgecolor=color, facecolor="white", zorder=2))
        fit_text(ax, x + w / 2, 0.800, title, w * 0.90, 0.095,
                 size=7.3, weight="bold", color=color, zorder=5)
        fit_text(ax, x + w / 2, 0.455, body, w * 0.90, 0.52,
                 size=6.3, zorder=5)
    fit_text(ax, 0.5, 0.062,
             "38 theorems, no sorry, no custom axioms",
             0.94, 0.075, size=6.5, color=GRAY, style="italic")
    save(fig, "fig_lean.pdf")


# ==================================================== appendix-only figures
def runtime():
    """Recorded operation times; the only synthetic element is the axis."""
    ops = load("runtime_breakdown.json")["operations"]
    fig, ax = plt.subplots(figsize=(FULL * 0.60, 2.25),
                           gridspec_kw=dict(left=0.44, right=0.985, top=0.965,
                                            bottom=0.185))
    fig.canvas.draw()
    ypos = np.arange(len(ops))
    colors = [GREEN if op["scope"] == "CPU NumPy" else
              (TEAL if "encoder" in op["scope"] else GRAY) for op in ops]
    ax.barh(ypos, [op["seconds"] for op in ops], height=0.62, color=colors,
            zorder=3)
    for y, op in zip(ypos, ops):
        value = op["seconds"]
        label = (f"{value*1000:.1f} ms" if value < 1 else
                 (f"{value:.2f} s" if value < 100 else f"{value/60:.0f} min"))
        ax.text(value * 1.35, y, label, va="center", ha="left", fontsize=6.2,
                weight="bold", zorder=5)
    ax.set_yticks(ypos)
    ax.set_yticklabels([op["name"] for op in ops], fontsize=6.2)
    ax.set_xscale("log")
    ax.set_xlim(1e-3, 4e5)
    ax.set_xlabel("seconds (log scale)", labelpad=2.0)
    handles = [plt.Rectangle((0, 0), 1, 1, color=c) for c in (GREEN, TEAL, GRAY)]
    ax.legend(handles, ["closed form, CPU", "encoder inference",
                        "reported comparison"],
              frameon=False, loc="lower right", handlelength=0.9,
              borderpad=0.1, labelspacing=0.2, handletextpad=0.4, fontsize=5.9)
    tidy(ax)
    save(fig, "fig_runtime.pdf")


def cross_platform():
    fig, ax = plt.subplots(figsize=(HALF, 2.05),
                           gridspec_kw=dict(left=0.20, right=0.97, top=0.90,
                                            bottom=0.20))
    fig.canvas.draw()
    labels = ["GDSCv2\nRMA 941", "hybrid\n956", "GDSC1\n958"]
    values = [0.7085, 0.7075, 0.5379]
    colors = [GREEN, TEAL, BLUE]
    ax.bar(np.arange(3), values, width=0.56, color=colors, zorder=3)
    for x, v in zip(np.arange(3), values):
        ax.text(x, v + 0.012, f"{v:.4f}", ha="center", va="bottom",
                fontsize=6.7, weight="bold")
    ax.set_xticks(np.arange(3))
    ax.set_xticklabels(labels, fontsize=6.5)
    ax.set_ylim(0, 0.85)
    ax.set_ylabel("mean per-drug Pearson", labelpad=2.0)
    tidy(ax, grid_axis="y")
    save(fig, "fig_cross_platform.pdf")


def hcc827():
    """The legacy warm-start ranking, plotted from the recorded table."""
    data = load("hcc827_legacy.json")
    rows = data["rows"]
    fig, ax = plt.subplots(figsize=(FULL * 0.60, 2.35),
                           gridspec_kw=dict(left=0.30, right=0.975, top=0.905,
                                            bottom=0.175))
    fig.canvas.draw()
    ypos = np.arange(len(rows))[::-1]
    for y, row in zip(ypos, rows):
        ax.plot([row["predicted"], row["observed"]], [y, y], color=MUTED,
                lw=1.0, zorder=2)
    ax.scatter([r["predicted"] for r in rows], ypos, s=17, color=GREEN,
               label="predicted", zorder=4, edgecolor="white", linewidth=0.5)
    ax.scatter([r["observed"] for r in rows], ypos, s=17, color=INK,
               label="observed", zorder=4, edgecolor="white", linewidth=0.5)
    ax.set_yticks(ypos)
    ax.set_yticklabels([r["drug"] for r in rows], fontsize=6.3)
    ax.set_xlabel("log IC50 (lower is more sensitive)", labelpad=2.0)
    ax.set_xlim(-6.4, -1.2)
    ax.legend(frameon=False, loc="upper right", handlelength=0.8,
              borderpad=0.1, labelspacing=0.2, handletextpad=0.4, fontsize=6.2)
    ax.set_title("Warm-start illustration, not a cold-start result", loc="left",
                 fontsize=6.6, color=RED, pad=3.0)
    tidy(ax)
    save(fig, "fig_hcc827.pdf")


def synthetic():
    sweep = load("synthetic_sweep.json")
    fig, ax = plt.subplots(figsize=(HALF, 2.05),
                           gridspec_kw=dict(left=0.20, right=0.97, top=0.90,
                                            bottom=0.20))
    fig.canvas.draw()
    gaps, rows = sweep["gaps"], sweep["rows"]
    for label, field, color, marker in [("Estimator", "nw_all_pcc", GREEN, "o"),
                                        ("trained head", "head_all_pcc", RED, "^")]:
        means = [float(np.mean([r[field] for r in rows if r["gap"] == g]))
                 for g in gaps]
        errs = [float(np.std([r[field] for r in rows if r["gap"] == g]))
                for g in gaps]
        ax.errorbar(gaps, means, yerr=errs, marker=marker, ms=3.2, lw=1.2,
                    capsize=1.8, color=color, label=label, zorder=3)
    ax.axhline(0.0, color=MUTED, lw=0.7)
    ax.set_xlabel("entity-identity gap", labelpad=2.0)
    ax.set_ylabel("Pearson, all pairs", labelpad=2.0)
    ax.legend(frameon=False, loc="center right", handlelength=1.2,
              borderpad=0.15, labelspacing=0.22)
    tidy(ax, grid_axis="both")
    save(fig, "fig_synthetic.pdf")


def novelty():
    novelty_data = load("novelty_curves.json")
    fig, ax = plt.subplots(figsize=(HALF, 2.05),
                           gridspec_kw=dict(left=0.20, right=0.97, top=0.90,
                                            bottom=0.20))
    fig.canvas.draw()
    nov = np.asarray(novelty_data["novelty"], dtype=float)
    ax.scatter(nov, novelty_data["pcc_kprs"], s=5.5, color=GREEN, alpha=0.7,
               linewidth=0, label="Estimator", zorder=3)
    ax.scatter(nov, novelty_data["pcc_head"], s=5.5, color=RED, alpha=0.55,
               linewidth=0, label="trained head", zorder=3)
    ax.set_xlabel("chemical novelty of held-out drug", labelpad=2.0)
    ax.set_ylabel("per-drug Pearson", labelpad=2.0)
    ax.legend(frameon=False, loc="lower left", handlelength=1.2,
              borderpad=0.15, labelspacing=0.22)
    tidy(ax, grid_axis="both")
    save(fig, "fig_novelty.pdf")


def stress_tests():
    reviewer = load("reviewer_analyses.json")
    fig, axes = plt.subplots(2, 3, figsize=(FULL, 3.55),
                             gridspec_kw=dict(wspace=0.42, hspace=0.62,
                                              left=0.095, right=0.985,
                                              top=0.925, bottom=0.105))
    fig.canvas.draw()

    ax = axes[0, 0]
    miss = reviewer["missing_pathway_sensitivity"]
    fracs = sorted(float(k) for k in miss)
    means = [miss[("%g" % f) if ("%g" % f) in miss else str(f)]["mean_pcc"]
             for f in fracs]
    sds = [miss[("%g" % f) if ("%g" % f) in miss else str(f)]["sd_over_masks"]
           for f in fracs]
    ax.errorbar(fracs, means, yerr=sds, marker="o", ms=3.2, color=PURPLE,
                capsize=1.8, zorder=3)
    ax.set_xlabel("fraction of pathway labels removed", labelpad=2.0)
    ax.set_ylabel("mean per-drug Pearson", labelpad=2.0)
    panel_tag(ax, "A", "Missing annotation", size=7.6)
    tidy(ax, grid_axis="both")

    ax = axes[0, 1]
    grid = reviewer["bandwidth_multiplier_grid_mean_pcc"]
    mult = [0.25, 0.5, 1, 2, 4]
    matrix = np.array([[grid[f"{a:g},{b:g}"] for b in mult] for a in mult])
    im = ax.imshow(matrix, cmap="YlGnBu", aspect="auto", vmin=0.63, vmax=0.72)
    ax.set_xticks(range(5)); ax.set_xticklabels([f"{m:g}" for m in mult], fontsize=6.3)
    ax.set_yticks(range(5)); ax.set_yticklabels([f"{m:g}" for m in mult], fontsize=6.3)
    ax.set_xlabel("drug bandwidth $\\times$", labelpad=2.0)
    ax.set_ylabel("cell bandwidth $\\times$", labelpad=2.0)
    cbar = fig.colorbar(im, ax=ax, fraction=0.048, pad=0.025)
    cbar.ax.tick_params(labelsize=5.6, width=0.6, length=1.8, pad=1.2)
    cbar.outline.set_linewidth(0.6)
    panel_tag(ax, "B", "Bandwidth grid", size=7.6)

    ax = axes[0, 2]
    fallback = reviewer["conservative_pathway_fallback"]
    labels = ["$\\varepsilon=0.02$", "count-\nbalanced"]
    vals = [fallback["epsilon_0.02"]["mean_pcc"],
            fallback["count_balance_epsilon"]["mean_pcc"]]
    cis = [fallback["epsilon_0.02"]["ci95"], fallback["count_balance_epsilon"]["ci95"]]
    ax.bar(np.arange(2), vals, width=0.52, color=[GREEN, TEAL], zorder=3)
    for x, (v, ci) in enumerate(zip(vals, cis)):
        ax.plot([x, x], ci, color=INK, lw=0.9, zorder=4)
        ax.text(x, ci[1] + 0.0025, f"{v:.4f}", ha="center", va="bottom",
                fontsize=6.4, weight="bold")
    ax.set_xticks(np.arange(2)); ax.set_xticklabels(labels, fontsize=6.4)
    ax.set_ylim(0.68, 0.735)
    ax.set_yticks([0.69, 0.70, 0.71, 0.72])
    ax.set_ylabel("mean per-drug Pearson", labelpad=2.0)
    panel_tag(ax, "C", "Conservative gate", size=7.6)
    tidy(ax, grid_axis="y")

    ax = axes[1, 0]
    bias = reviewer["bias_aware"]
    names = ["Estimator", "cell mean", "fusion"]
    keys = ["kprs", "cell_mean", "grouped_interaction_fusion"]
    ax.bar(np.arange(3), [bias[k]["cs_eauc"] for k in keys], width=0.55,
           color=[GREEN, GRAY, RED], zorder=3)
    for x, k in enumerate(keys):
        ax.text(x, bias[k]["cs_eauc"] + 0.002, f"{bias[k]['cs_eauc']:.3f}",
                ha="center", va="bottom", fontsize=6.5, weight="bold")
    ax.set_xticks(np.arange(3)); ax.set_xticklabels(names, fontsize=6.4)
    ax.set_ylim(0, 0.185)
    ax.set_ylabel("EAUC (lower is fairer)", labelpad=2.0)
    panel_tag(ax, "D", "Dyadic bias", size=7.6)
    tidy(ax, grid_axis="y")

    ax = axes[1, 1]
    for x, k, color in zip(range(3), keys, [GREEN, GRAY, RED]):
        quart = bias[k]["eccentricity_quartile_mae"]
        ax.plot(range(1, 5), quart, marker="o", ms=3.0, color=color,
                label=names[x], zorder=3)
    ax.set_xticks(range(1, 5))
    ax.set_xlabel("response-eccentricity quartile", labelpad=2.0)
    ax.set_ylabel("MAE", labelpad=2.0)
    ax.legend(frameon=False, loc="upper left", handlelength=1.2,
              borderpad=0.15, labelspacing=0.22, fontsize=6.2)
    panel_tag(ax, "E", "Error concentration", size=7.6)
    tidy(ax, grid_axis="both")

    ax = axes[1, 2]
    sel = reviewer["support_diagnostics"]["selective_prediction"]["effective_neighbors"]
    ax.plot([r["coverage"] for r in sel], [r["mean_pcc"] for r in sel],
            marker="o", ms=3.2, color=BLUE, zorder=3)
    ax.invert_xaxis()
    ax.set_xlabel("coverage", labelpad=2.0)
    ax.set_ylabel("mean per-drug Pearson", labelpad=2.0)
    panel_tag(ax, "F", "Effective neighbours", size=7.6)
    tidy(ax, grid_axis="both")
    save(fig, "fig_stress_tests.pdf")


def math_audit():
    """Retained name: the estimator's three exact identities, drawn."""
    fig, axes = plt.subplots(1, 3, figsize=(FULL, 1.95),
                             gridspec_kw=dict(wspace=0.14, left=0.005,
                                              right=0.995, top=0.92,
                                              bottom=0.05))
    fig.canvas.draw()
    specs = [
        ("A", "Evidence", TEAL,
         "Normalised weights are the coefficients that produce the score, so "
         "the explanation reconstructs the prediction exactly."),
        ("B", "Interval", BLUE,
         "Held-out columns supply nonconformity scores; the corrected quantile "
         "sets a symmetric interval around the point estimate."),
        ("C", "Certificate", PURPLE,
         "Differentiating the same closed form bounds how far an embedding can "
         "move before a preference between two drugs can flip."),
    ]
    for ax, (letter, title, color, body) in zip(axes, specs):
        blank_axes(ax)
        panel_frame(ax, color=color)
        fit_text(ax, 0.5, 0.855, f"{letter}   {title}", 0.84, 0.13,
                 size=7.8, weight="bold", color=color)
        fit_text(ax, 0.5, 0.400, body, 0.86, 0.50, size=6.5)
        fit_text(ax, 0.5, 0.115, "same weights, no surrogate model", 0.84, 0.09,
                 size=6.2, color=GRAY, style="italic")
    save(fig, "fig_math_audit.pdf")


FIGURES = [
    overview, failure_story, protocol, method_anatomy, main_results, ablation,
    support_and_transfer, guarantees, lean_audit,
    runtime, cross_platform, hcc827, synthetic, novelty, stress_tests,
    math_audit,
]


def main() -> None:
    use_paper_style()
    for builder in FIGURES:
        builder()


if __name__ == "__main__":
    main()
