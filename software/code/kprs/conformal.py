"""Pairwise diagnostics and drug-group conformal intervals for cold start."""

from __future__ import annotations

import numpy as np


def loo_conformal_scores(R: np.ndarray, mask: np.ndarray, preds: np.ndarray,
                         train_drug_idx: np.ndarray) -> np.ndarray:
    """Nonconformity scores s_ij = |R_ij - Rhat_ij| for observed training pairs.

    `preds` must be the LODO prediction matrix (preds[:, j] is the prediction
    for drug j made without drug j's labels).
    """
    scores = []
    for j in train_drug_idx:
        sel = mask[:, j].astype(bool)
        if sel.sum() == 0:
            continue
        scores.append(np.abs(R[sel, j] - preds[sel, j]))
    return np.concatenate(scores) if scores else np.array([])


def conformal_interval(test_drug_preds: np.ndarray,
                       calibration_scores: np.ndarray,
                       alpha: float = 0.1) -> tuple[float, float]:
    """Split-conformal interval [pred - q, pred + q].

    q = (1 - alpha) empirical quantile of calibration scores
    (with the finite-sample correction (n+1)/n).
    """
    n = calibration_scores.size
    if n == 0:
        raise ValueError("no calibration scores")
    level = np.ceil((1.0 - alpha) * (n + 1)) / n
    level = min(level, 1.0)
    q = float(np.quantile(calibration_scores, level))
    return q, q


def evaluate_conformal(R: np.ndarray, mask: np.ndarray, preds: np.ndarray,
                       calib_drug_idx: np.ndarray, test_drug_idx: np.ndarray,
                       alpha: float = 0.1) -> dict:
    """Empirical coverage and interval width of LOO conformal prediction.

    Calibration drugs supply nonconformity scores; test drugs receive the
    marginal interval. Returns coverage (fraction of held-out test
    observations inside the interval) and mean width.
    """
    scores = loo_conformal_scores(R, mask, preds, calib_drug_idx)
    q_lo, q_hi = conformal_interval(None, scores, alpha)
    covered, total, widths = 0, 0, []
    for j in test_drug_idx:
        sel = mask[:, j].astype(bool)
        if sel.sum() == 0:
            continue
        inside = (R[sel, j] >= preds[sel, j] - q_hi) & (
            R[sel, j] <= preds[sel, j] + q_hi)
        covered += int(inside.sum())
        total += int(sel.sum())
        widths.append(2.0 * q_hi)
    return {
        "coverage": covered / total if total else float("nan"),
        "mean_width": float(np.mean(widths)) if widths else float("nan"),
        "q": q_hi,
        "alpha": alpha,
        "n_calib_scores": int(scores.size),
    }


def drug_group_scores(R: np.ndarray, mask: np.ndarray, preds: np.ndarray,
                      drug_idx: np.ndarray) -> np.ndarray:
    """One max-absolute-error score per drug.

    Grouping retains arbitrary within-drug dependence.  Under exchangeability
    of drug tasks, split conformal applied to these scores covers all observed
    responses of a new drug simultaneously with the nominal probability.
    """
    scores = []
    for j in np.asarray(drug_idx, dtype=int):
        sel = mask[:, j].astype(bool)
        if sel.any():
            scores.append(float(np.max(np.abs(R[sel, j] - preds[sel, j]))))
    return np.asarray(scores, dtype=np.float64)


def evaluate_group_conformal(R: np.ndarray, mask: np.ndarray,
                             preds: np.ndarray,
                             calib_drug_idx: np.ndarray,
                             test_drug_idx: np.ndarray,
                             alpha: float = 0.1) -> dict:
    """Evaluate simultaneous drug-level coverage using max group scores."""
    scores = drug_group_scores(R, mask, preds, calib_drug_idx)
    _, q = conformal_interval(None, scores, alpha)
    covered_groups, total_groups = 0, 0
    covered_pairs, total_pairs = 0, 0
    for j in np.asarray(test_drug_idx, dtype=int):
        sel = mask[:, j].astype(bool)
        if not sel.any():
            continue
        inside = np.abs(R[sel, j] - preds[sel, j]) <= q
        covered_groups += int(bool(inside.all()))
        total_groups += 1
        covered_pairs += int(inside.sum())
        total_pairs += int(inside.size)
    return {
        "group_coverage": (covered_groups / total_groups
                           if total_groups else float("nan")),
        "pair_coverage": (covered_pairs / total_pairs
                          if total_pairs else float("nan")),
        "mean_width": 2.0 * q,
        "q": q,
        "alpha": alpha,
        "n_calib_drugs": int(scores.size),
        "n_test_drugs": int(total_groups),
    }


def drug_quantile_scores(R: np.ndarray, mask: np.ndarray, preds: np.ndarray,
                         drug_idx: np.ndarray,
                         within_level: float = 0.9) -> np.ndarray:
    """One within-drug absolute-error quantile per calibration drug."""
    if not 0.0 < within_level <= 1.0:
        raise ValueError("within_level must lie in (0, 1]")
    scores = []
    for j in np.asarray(drug_idx, dtype=int):
        sel = mask[:, j].astype(bool)
        if sel.any():
            err = np.abs(R[sel, j] - preds[sel, j])
            scores.append(float(np.quantile(err, within_level, method="higher")))
    return np.asarray(scores, dtype=np.float64)


def evaluate_quantile_group_conformal(
    R: np.ndarray,
    mask: np.ndarray,
    preds: np.ndarray,
    calib_drug_idx: np.ndarray,
    test_drug_idx: np.ndarray,
    alpha: float = 0.1,
    within_level: float = 0.9,
) -> dict:
    """Block-exchangeable interval targeting within-profile coverage.

    A single score (the prescribed within-drug error quantile) is exchanged
    across drug tasks.  The reported ``profile_coverage`` is the fraction of
    test drugs for which at least ``within_level`` of observed cells are
    covered.  This is weaker and typically sharper than simultaneous max-score
    protection, while retaining drugs—not individual cells—as the calibration
    units.
    """
    scores = drug_quantile_scores(R, mask, preds, calib_drug_idx, within_level)
    _, q = conformal_interval(None, scores, alpha)
    covered_profiles, total_profiles = 0, 0
    covered_pairs, total_pairs = 0, 0
    per_drug_coverage = []
    for j in np.asarray(test_drug_idx, dtype=int):
        sel = mask[:, j].astype(bool)
        if not sel.any():
            continue
        inside = np.abs(R[sel, j] - preds[sel, j]) <= q
        fraction = float(np.mean(inside))
        per_drug_coverage.append(fraction)
        covered_profiles += int(fraction >= within_level)
        total_profiles += 1
        covered_pairs += int(inside.sum())
        total_pairs += int(inside.size)
    return {
        "profile_coverage": (covered_profiles / total_profiles
                             if total_profiles else float("nan")),
        "pair_coverage": (covered_pairs / total_pairs
                          if total_pairs else float("nan")),
        "median_within_drug_coverage": (float(np.median(per_drug_coverage))
                                        if per_drug_coverage else float("nan")),
        "mean_width": 2.0 * q,
        "q": q,
        "alpha": alpha,
        "within_level": within_level,
        "n_calib_drugs": int(scores.size),
        "n_test_drugs": int(total_profiles),
    }
