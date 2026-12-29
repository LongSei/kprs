"""Reviewer-requested robustness, selection, and dyadic-control analyses.

This script is intentionally self-contained and runs on the exact 941-cell
GDSCv2 matrix used by the paper.  It adds no response-supervised choice to
K-PRS: bandwidth and pathway sweeps are sensitivity analyses, while the
reported operating point remains fixed before outcomes are inspected.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
CODE = ROOT / "code"
sys.path.insert(0, str(CODE))

from kprs.baselines import baseline_cell_mean  # noqa: E402
from kprs.conformal import (evaluate_group_conformal,  # noqa: E402
                            evaluate_quantile_group_conformal)
from kprs.kernels import (kernel_support_scores, median_bandwidth,  # noqa: E402
                          pathway_prior_matrix, rbf_cosine_kernel)
from kprs.metrics import (bootstrap_ci, cold_start_eauc, pearson)  # noqa: E402
from kprs.nw import (center_per_drug, predict_drug_group_holdout,  # noqa: E402
                     predict_lodo)
from kprs.xai import (affine_raw_response_coefficients,  # noqa: E402
                      evidence_perturbation_radius)


def pathway_labels(dataset: np.lib.npyio.NpzFile) -> np.ndarray:
    table = pd.read_csv(CODE / "data/raw/gdsc/screened_compounds_rel_8.5.csv")
    table["DRUG_ID"] = pd.to_numeric(table["DRUG_ID"], errors="coerce")
    mapping = dict(zip(table["DRUG_ID"],
                       table["TARGET_PATHWAY"].fillna("Unknown")))
    return np.asarray([mapping.get(int(x), "Unknown")
                       for x in dataset["drug_ids"]], dtype=object)


def summarize(R: np.ndarray, mask: np.ndarray, preds: np.ndarray,
              drugs: np.ndarray | None = None) -> dict:
    if drugs is None:
        drugs = np.arange(R.shape[1])
    drugs = np.asarray(drugs, dtype=int)
    values = []
    squared = []
    for j in drugs:
        sel = mask[:, j].astype(bool) & np.isfinite(preds[:, j])
        if sel.sum() < 2:
            values.append(np.nan)
            continue
        values.append(pearson(R[sel, j], preds[sel, j]))
        squared.append(np.square(R[sel, j] - preds[sel, j]))
    values = np.asarray(values, dtype=np.float64)
    finite = np.isfinite(values)
    ci = bootstrap_ci(values[finite], seed=0)
    return {
        "mean_pcc": float(np.mean(values[finite])),
        "median_pcc": float(np.median(values[finite])),
        "ci95": list(ci),
        "rmse": float(np.sqrt(np.mean(np.concatenate(squared)))),
        "n_drugs": int(finite.sum()),
        "per_drug_pcc": values.tolist(),
    }


def pathway_count_balance_epsilon(labels: np.ndarray) -> float:
    normalized = np.asarray([str(x).strip().lower() for x in labels])
    known = ~np.isin(normalized, ["", "unknown", "unclassified", "other"])
    ratios = []
    for j, label in enumerate(labels):
        if not known[j]:
            continue
        same = int(np.sum((labels == label) & known)) - 1
        different = len(labels) - 1 - same
        if same > 0 and different > 0:
            ratios.append(same / different)
    return float(np.median(ratios))


def selective_results(summary: dict, scores: dict[str, np.ndarray]) -> dict:
    pcc = np.asarray(summary["per_drug_pcc"], dtype=np.float64)
    out = {}
    for name, score in scores.items():
        order = np.argsort(np.asarray(score))[::-1]
        rows = []
        for coverage in [1.0, 0.9, 0.8, 0.75, 0.5]:
            count = max(1, int(np.ceil(coverage * len(order))))
            keep = order[:count]
            rows.append({
                "coverage": coverage,
                "n_drugs": count,
                "mean_pcc": float(np.nanmean(pcc[keep])),
                "threshold": float(np.min(np.asarray(score)[keep])),
            })
        out[name] = rows
    return out


def two_step_prediction(
    Kc_eig: tuple[np.ndarray, np.ndarray],
    Kd: np.ndarray,
    R: np.ndarray,
    mask: np.ndarray,
    train: np.ndarray,
    test: np.ndarray,
    lambda_cell: float,
    lambda_drug: float,
) -> np.ndarray:
    evals, evecs = Kc_eig
    Rc, means = center_per_drug(R[:, train], mask[:, train])
    shrink = np.clip(evals, 0.0, None) / (
        np.clip(evals, 0.0, None) + lambda_cell)
    smooth = evecs @ (shrink[:, None] * (evecs.T @ Rc))
    K_train = Kd[np.ix_(train, train)]
    K_cross = Kd[np.ix_(train, test)]
    weights = np.linalg.solve(
        K_train + lambda_drug * np.eye(len(train)), K_cross)
    global_mean = float(np.mean(means))
    offsets = global_mean + (means - global_mean) @ weights
    return smooth @ weights + offsets[None, :]


def nested_grouped_controls(
    Zc: np.ndarray,
    Zd: np.ndarray,
    R: np.ndarray,
    mask: np.ndarray,
    prior: np.ndarray,
    eps: float,
    sigma_c: float,
    sigma_d: float,
) -> dict:
    """Five outer drug folds and three inner folds for two-step KRR tuning."""
    m = R.shape[1]
    rng = np.random.default_rng(2027)
    outer_folds = [np.asarray(x, dtype=int)
                   for x in np.array_split(rng.permutation(m), 5)]
    Kc = rbf_cosine_kernel(Zc, Zc, sigma_c)
    Kchem = rbf_cosine_kernel(Zd, Zd, sigma_d)
    Kd = Kchem * (prior + eps * (1.0 - prior))
    eig = np.linalg.eigh(Kc)
    lambda_cells = [0.01, 0.1, 1.0]
    lambda_drugs = [0.01, 0.1, 1.0, 10.0]
    preds_ts = np.full_like(R, np.nan, dtype=np.float64)
    preds_kprs = np.full_like(R, np.nan, dtype=np.float64)
    preds_cell = np.full_like(R, np.nan, dtype=np.float64)
    selections = []

    for outer_id, test in enumerate(outer_folds):
        train = np.setdiff1d(np.arange(m), test)
        inner_rng = np.random.default_rng(1000 + outer_id)
        inner_folds = [np.asarray(x, dtype=int) for x in
                       np.array_split(inner_rng.permutation(train), 3)]
        grid_scores = {(lc, ld): [] for lc in lambda_cells
                       for ld in lambda_drugs}
        for validation in inner_folds:
            inner_train = np.setdiff1d(train, validation)
            for lc in lambda_cells:
                for ld in lambda_drugs:
                    pred = two_step_prediction(
                        eig, Kd, R, mask, inner_train, validation, lc, ld)
                    vals = []
                    for col, j in enumerate(validation):
                        sel = mask[:, j].astype(bool)
                        vals.append(pearson(R[sel, j], pred[sel, col]))
                    grid_scores[(lc, ld)].append(float(np.nanmean(vals)))
        selected = max(grid_scores, key=lambda pair: np.mean(grid_scores[pair]))
        selections.append({
            "outer_fold": outer_id,
            "lambda_cell": selected[0],
            "lambda_drug": selected[1],
            "inner_mean_pcc": float(np.mean(grid_scores[selected])),
        })
        pred = two_step_prediction(eig, Kd, R, mask, train, test, *selected)
        preds_ts[:, test] = pred

        group_pred, _ = predict_drug_group_holdout(
            Zc, Zd, R, mask, test, sigmas=(sigma_c, sigma_d),
            drug_prior=prior, eps=eps)
        preds_kprs[:, test] = group_pred[:, test]

        den = mask[:, train].sum(axis=1)
        cell_mean = np.divide((R[:, train] * mask[:, train]).sum(axis=1), den,
                              out=np.full(R.shape[0], np.nan), where=den > 0)
        preds_cell[:, test] = cell_mean[:, None]

    return {
        "protocol": {
            "outer_folds": 5,
            "inner_folds": 3,
            "seed": 2027,
            "lambda_cell_grid": lambda_cells,
            "lambda_drug_grid": lambda_drugs,
            "missing_response_policy": "zero centered residual (training-drug mean)",
        },
        "selections": selections,
        "kprs": summarize(R, mask, preds_kprs),
        "two_step_krr": summarize(R, mask, preds_ts),
        "cell_mean": summarize(R, mask, preds_cell),
    }


def evidence_certificate(
    Kc: np.ndarray,
    Kd: np.ndarray,
    R: np.ndarray,
    mask: np.ndarray,
    n_cells: int = 100,
) -> dict:
    Rc, means = center_per_drug(R, mask)
    numerator = Kc @ Rc @ Kd.T
    denominator = Kc @ mask @ Kd.T
    warm = np.divide(numerator, denominator, out=np.zeros_like(numerator),
                     where=denominator > 0) + means[None, :]
    rng = np.random.default_rng(17)
    cells = rng.choice(R.shape[0], size=min(n_cells, R.shape[0]), replace=False)
    margins, radii = [], []
    for i in cells:
        order = np.argsort(warm[i])
        d1, d2 = int(order[0]), int(order[1])
        gammas = []
        for d in (d1, d2):
            pair_weight = np.outer(Kc[i], Kd[d]) * mask
            alpha = pair_weight / pair_weight.sum()
            beta = np.zeros(R.shape[1], dtype=np.float64)
            beta[d] = 1.0
            gammas.append(affine_raw_response_coefficients(alpha, mask, beta))
        margin = float(warm[i, d2] - warm[i, d1])
        margins.append(margin)
        radii.append(evidence_perturbation_radius(margin, gammas[0], gammas[1]))
    radii = np.asarray(radii)
    return {
        "n": int(len(radii)),
        "unit": "log-IC50 perturbation per observed response",
        "mean_margin": float(np.mean(margins)),
        "median_radius": float(np.median(radii)),
        "q10_radius": float(np.quantile(radii, 0.1)),
        "q90_radius": float(np.quantile(radii, 0.9)),
        "fraction_radius_ge_0.05": float(np.mean(radii >= 0.05)),
        "fraction_radius_ge_0.10": float(np.mean(radii >= 0.10)),
        "fraction_radius_ge_0.25": float(np.mean(radii >= 0.25)),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default="results/reviewer_analyses.json")
    args = parser.parse_args()

    dataset = np.load(CODE / "data/processed/gdsc2_full.npz", allow_pickle=True)
    R, mask = dataset["R"], dataset["mask"]
    Zc = np.load(CODE / "embeddings/cell_scgpt_full_avg.npy")
    Zd = np.load(CODE / "embeddings/drug_ecfp4_chemberta_cat.npy")
    labels = pathway_labels(dataset)
    literal_prior = np.equal.outer(labels, labels).astype(np.float64)
    conservative_prior = pathway_prior_matrix(labels)
    sigma_c, sigma_d = median_bandwidth(Zc), median_bandwidth(Zd)

    headline, _ = predict_lodo(
        Zc, Zd, R, mask, sigmas=(sigma_c, sigma_d),
        drug_prior=literal_prior, eps=0.02)
    headline_summary = summarize(R, mask, headline)
    conservative, _ = predict_lodo(
        Zc, Zd, R, mask, sigmas=(sigma_c, sigma_d),
        drug_prior=conservative_prior, eps=0.02)
    balance_eps = pathway_count_balance_epsilon(labels)
    balance_pred, _ = predict_lodo(
        Zc, Zd, R, mask, sigmas=(sigma_c, sigma_d),
        drug_prior=conservative_prior, eps=balance_eps)

    bandwidth_grid = {}
    for cell_multiplier in [0.25, 0.5, 1.0, 2.0, 4.0]:
        for drug_multiplier in [0.25, 0.5, 1.0, 2.0, 4.0]:
            pred, _ = predict_lodo(
                Zc, Zd, R, mask,
                sigmas=(sigma_c * cell_multiplier,
                        sigma_d * drug_multiplier),
                drug_prior=literal_prior, eps=0.02)
            bandwidth_grid[f"{cell_multiplier:g},{drug_multiplier:g}"] = (
                summarize(R, mask, pred)["mean_pcc"])

    epsilon_grid = {}
    for eps in [0.001, 0.005, 0.01, 0.02, 0.05, 0.1, 0.25, 1.0]:
        pred, _ = predict_lodo(
            Zc, Zd, R, mask, sigmas=(sigma_c, sigma_d),
            drug_prior=conservative_prior, eps=eps)
        epsilon_grid[f"{eps:g}"] = summarize(R, mask, pred)["mean_pcc"]

    missing_pathway = {}
    for fraction in [0.0, 0.1, 0.25, 0.5, 1.0]:
        values = []
        for seed in [0, 1, 2]:
            masked = labels.copy()
            rng = np.random.default_rng(seed)
            count = int(round(fraction * len(labels)))
            if count:
                masked[rng.choice(len(labels), size=count, replace=False)] = "Unknown"
            prior = pathway_prior_matrix(masked)
            pred, _ = predict_lodo(
                Zc, Zd, R, mask, sigmas=(sigma_c, sigma_d),
                drug_prior=prior, eps=balance_eps)
            values.append(summarize(R, mask, pred)["mean_pcc"])
        missing_pathway[f"{fraction:g}"] = {
            "mean_pcc": float(np.mean(values)),
            "sd_over_masks": float(np.std(values)),
        }

    Kchem = rbf_cosine_kernel(Zd, Zd, sigma_d)
    Kd_literal = Kchem * (literal_prior + 0.02 * (1.0 - literal_prior))
    support = kernel_support_scores(Kd_literal)
    selective = selective_results(headline_summary, support)

    rng = np.random.default_rng(0)
    perm = rng.permutation(R.shape[1])
    calib, test = perm[: R.shape[1] // 2], perm[R.shape[1] // 2:]
    conformal = {
        "simultaneous_max": evaluate_group_conformal(
            R, mask, headline, calib, test, alpha=0.1),
        "quantile_90": evaluate_quantile_group_conformal(
            R, mask, headline, calib, test, alpha=0.1, within_level=0.9),
    }

    cell_mean = baseline_cell_mean(R, mask)
    bias = {
        "kprs": cold_start_eauc(R, mask, headline),
        "cell_mean": cold_start_eauc(R, mask, cell_mean),
    }

    grouped = nested_grouped_controls(
        Zc, Zd, R, mask, conservative_prior, balance_eps,
        sigma_c, sigma_d)
    fusion_json = CODE / "results/grouped_fusion.json"
    fusion_predictions = CODE / "results/grouped_fusion.npy"
    if fusion_json.exists() and fusion_predictions.exists():
        fusion = json.loads(fusion_json.read_text())
        grouped["interaction_fusion"] = fusion["summary"]
        grouped["interaction_fusion_protocol"] = fusion["protocol"]
        bias["grouped_interaction_fusion"] = cold_start_eauc(
            R, mask, np.load(fusion_predictions))

    Kc = rbf_cosine_kernel(Zc, Zc, sigma_c)
    Kd_conservative = Kchem * (
        conservative_prior + balance_eps * (1.0 - conservative_prior))
    evidence = evidence_certificate(Kc, Kd_conservative, R, mask)

    out = {
        "headline_reproduction": headline_summary,
        "fixed_parameters": {
            "sigma_cell": sigma_c,
            "sigma_drug": sigma_d,
            "epsilon_original": 0.02,
            "epsilon_count_balance": balance_eps,
        },
        "conservative_pathway_fallback": {
            "epsilon_0.02": summarize(R, mask, conservative),
            "count_balance_epsilon": summarize(R, mask, balance_pred),
        },
        "bandwidth_multiplier_grid_mean_pcc": bandwidth_grid,
        "epsilon_sensitivity_mean_pcc": epsilon_grid,
        "missing_pathway_sensitivity": missing_pathway,
        "support_diagnostics": {
            "scores": {k: v.tolist() for k, v in support.items()},
            "selective_prediction": selective,
        },
        "conformal": conformal,
        "bias_aware": bias,
        "grouped_lodo_controls": grouped,
        "evidence_noise_certificate": evidence,
    }
    output = Path(args.out)
    if not output.is_absolute():
        output = CODE / output
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(out, indent=2))
    print(json.dumps({
        "headline": headline_summary["mean_pcc"],
        "conservative": out["conservative_pathway_fallback"]
                           ["count_balance_epsilon"]["mean_pcc"],
        "grouped": {k: grouped[k]["mean_pcc"]
                    for k in ["kprs", "two_step_krr", "cell_mean"]},
        "evidence_radius": evidence["median_radius"],
        "quantile_group_width": conformal["quantile_90"]["mean_width"],
    }, indent=2))
    print("saved", output)


if __name__ == "__main__":
    main()
