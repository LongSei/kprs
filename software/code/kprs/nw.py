"""Nadaraya-Watson estimation with per-drug centering and LODO evaluation."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .kernels import median_bandwidth, product_kernel_prediction, rbf_cosine_kernel


@dataclass
class KPRSResult:
    """Result of a full LODO evaluation."""
    per_drug_pcc: np.ndarray          # (m,) Pearson per held-out drug
    mean_pcc: float
    median_pcc: float
    sigma_drug: float                 # std of per-drug PCC
    sigma_seed: float | None          # std of mean PCC across subsample seeds
    rmse: float
    per_drug_rmse: np.ndarray
    per_drug_spearman: np.ndarray
    mean_spearman: float


def center_per_drug(R: np.ndarray, mask: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Rnorm_ij = R_ij - mean over observed cells for drug j.

    Returns (centered response matrix, per-drug means). Unobserved entries are
    set to 0 in the centered matrix.
    """
    R = np.asarray(R, dtype=np.float64)
    mask = np.asarray(mask, dtype=np.float64)
    counts = mask.sum(axis=0)
    means = np.divide((R * mask).sum(axis=0), counts,
                      out=np.zeros_like(counts), where=counts > 0)
    centered = (R - means[None, :]) * mask
    return centered, means


def fit_bandwidths(Zc: np.ndarray, Zd: np.ndarray,
                   held_out_drug_idx: int | None = None,
                   rng: int = 0) -> tuple[float, float]:
    """Median-heuristic bandwidths.

    sigma_c computed from cell-embedding geometry only. sigma_d computed from
    drug-embedding geometry excluding the held-out drug (inductive choice).
    """
    sigma_c = median_bandwidth(Zc, rng=rng)
    if held_out_drug_idx is not None:
        keep = np.arange(Zd.shape[0]) != held_out_drug_idx
        Zd = Zd[keep]
    sigma_d = median_bandwidth(Zd, rng=rng)
    return float(sigma_c), float(sigma_d)


def predict_lodo(Zc: np.ndarray, Zd: np.ndarray, R: np.ndarray, mask: np.ndarray,
                 sigmas: tuple[float, float] | None = None,
                 drug_prior: np.ndarray | None = None,
                 eps: float = 0.02,
                 rng: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """Leave-One-Drug-Out Nadaraya-Watson prediction.

    For each held-out drug d*, trains on all pairs of other drugs and predicts
    across cells. No statistic ever touches the held-out drug's labels.

    Args:
        drug_prior: optional (m, m) prior kernel (e.g., pathway indicator)
            multiplied with the chemistry kernel: Kd = Kchem * (prior + eps).
        eps: off-prior weight for the drug prior kernel.

    Returns:
        preds: (n, m) full predicted matrix (preds[:, j] valid for drug j's
               held-out entries)
        sigmas: (sigma_c, sigma_d) used.
    """
    n, m = R.shape
    preds = np.full((n, m), np.nan, dtype=np.float64)
    if sigmas is None:
        sigma_c = median_bandwidth(Zc, rng=rng)
    else:
        sigma_c = sigmas[0]

    if drug_prior is not None:
        drug_prior = np.asarray(drug_prior, dtype=np.float64)
        prior = drug_prior + eps * (1.0 - drug_prior)

    # Cell geometry is identical for every held-out drug.  Parenthesizing the
    # matrix products as Kc @ (Rc @ w) avoids materializing an n-by-m product
    # in each fold while preserving the estimator exactly.
    Kc = rbf_cosine_kernel(Zc, Zc, sigma_c)

    for j in range(m):
        other = np.arange(m) != j
        # Inductive bandwidth: exclude held-out drug from geometry
        sigma_d = sigmas[1] if sigmas is not None else median_bandwidth(
            Zd[other], rng=rng)

        Rc, means = center_per_drug(R[:, other], mask[:, other])
        # Cold-start drug mean: kernel interpolation of training drug means
        w = rbf_cosine_kernel(Zd[j:j + 1], Zd[other], sigma_d).ravel()
        if drug_prior is not None:
            w = w * prior[j][other]
        wsum = w.sum()
        if wsum <= 0:
            mu_hat = float(np.mean(means))
        else:
            mu_hat = float(w @ means / wsum)

        # Predictions for all cells for the held-out drug
        num = Kc @ (Rc @ w)
        den = Kc @ (mask[:, other] @ w)
        out = np.divide(num, den, out=np.zeros_like(num), where=den > 0)
        preds[:, j] = out + mu_hat

    return preds, (sigma_c, sigma_d)


def predict_drug_group_holdout(
    Zc: np.ndarray,
    Zd: np.ndarray,
    R: np.ndarray,
    mask: np.ndarray,
    held_out_drug_idx: np.ndarray,
    sigmas: tuple[float, float] | None = None,
    drug_prior: np.ndarray | None = None,
    eps: float = 0.02,
    rng: int = 0,
) -> tuple[np.ndarray, tuple[float, float]]:
    """Predict a group of drugs after excluding all their response columns.

    This is a stricter grouped-LDO control used for fair comparison with
    trained models: one model is fit per outer fold, and no response statistic
    from any held-out drug enters centering, tuning, or prediction.
    """
    n, m = R.shape
    held_out = np.zeros(m, dtype=bool)
    held_out[np.asarray(held_out_drug_idx, dtype=int)] = True
    train = ~held_out
    if not train.any() or not held_out.any():
        raise ValueError("both training and held-out drugs are required")

    if sigmas is None:
        sigma_c = median_bandwidth(Zc, rng=rng)
        sigma_d = median_bandwidth(Zd[train], rng=rng)
    else:
        sigma_c, sigma_d = sigmas

    Rc, means = center_per_drug(R[:, train], mask[:, train])
    Kc = rbf_cosine_kernel(Zc, Zc, sigma_c)
    preds = np.full((n, m), np.nan, dtype=np.float64)
    prior = None
    if drug_prior is not None:
        P = np.asarray(drug_prior, dtype=np.float64)
        prior = P + eps * (1.0 - P)

    for j in np.flatnonzero(held_out):
        w = rbf_cosine_kernel(Zd[j:j + 1], Zd[train], sigma_d).ravel()
        if prior is not None:
            w *= prior[j, train]
        wsum = float(w.sum())
        mu_hat = (float(w @ means / wsum) if wsum > 0
                  else float(np.mean(means)))
        num = Kc @ (Rc @ w)
        den = Kc @ (mask[:, train] @ w)
        centered = np.divide(num, den, out=np.zeros_like(num), where=den > 0)
        preds[:, j] = centered + mu_hat
    return preds, (float(sigma_c), float(sigma_d))


def predict_warm(Zc: np.ndarray, Zd: np.ndarray, R: np.ndarray, mask: np.ndarray,
                 sigmas: tuple[float, float] | None = None,
                 drug_prior: np.ndarray | None = None,
                 eps: float = 0.02,
                 rng: int = 0) -> tuple[np.ndarray, tuple[float, float]]:
    """Predict every cell--drug pair using all observed drugs.

    This vectorized warm-start path is intended for recommendation diagnostics,
    not for the LODO benchmark.  Per-drug centering is the same as in
    :func:`predict_lodo`, and the known drug offset is added back exactly.
    ``drug_prior`` and ``eps`` gate the drug kernel exactly as in
    :func:`predict_lodo`, so warm-start diagnostics can describe the same
    estimator as the headline LODO run.
    """
    if sigmas is None:
        sigma_c, sigma_d = fit_bandwidths(Zc, Zd, rng=rng)
    else:
        sigma_c, sigma_d = sigmas
    Rc, means = center_per_drug(R, mask)
    Kc = rbf_cosine_kernel(Zc, Zc, sigma_c)
    Kd = rbf_cosine_kernel(Zd, Zd, sigma_d)
    if drug_prior is not None:
        drug_prior = np.asarray(drug_prior, dtype=np.float64)
        Kd = Kd * (drug_prior + eps * (1.0 - drug_prior))
    num = Kc @ Rc @ Kd.T
    den = Kc @ mask @ Kd.T
    centered = np.divide(num, den, out=np.zeros_like(num), where=den > 0)
    return centered + means[None, :], (float(sigma_c), float(sigma_d))


def pearson(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Pearson correlation with safe degenerate handling."""
    y_true = np.asarray(y_true, dtype=np.float64)
    y_pred = np.asarray(y_pred, dtype=np.float64)
    valid = np.isfinite(y_true) & np.isfinite(y_pred)
    if valid.sum() < 2:
        return float("nan")
    y_true, y_pred = y_true[valid], y_pred[valid]
    if y_true.std() == 0 or y_pred.std() == 0:
        return float("nan")
    return float(np.corrcoef(y_true, y_pred)[0, 1])


def spearman(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    from scipy.stats import spearmanr
    valid = np.isfinite(y_true) & np.isfinite(y_pred)
    if valid.sum() < 2:
        return float("nan")
    return float(spearmanr(y_true[valid], y_pred[valid]).statistic)


def evaluate_lodo(R: np.ndarray, mask: np.ndarray, preds: np.ndarray) -> KPRSResult:
    """Score a LODO prediction matrix against held-out labels."""
    n, m = R.shape
    pccs, rmses, sps = [], [], []
    for j in range(m):
        sel = mask[:, j].astype(bool)
        if sel.sum() < 2:
            pccs.append(np.nan)
            rmses.append(np.nan)
            sps.append(np.nan)
            continue
        pccs.append(pearson(R[sel, j], preds[sel, j]))
        rmses.append(float(np.sqrt(np.mean((R[sel, j] - preds[sel, j]) ** 2))))
        sps.append(spearman(R[sel, j], preds[sel, j]))
    pccs = np.array(pccs)
    rmses = np.array(rmses)
    sps = np.array(sps)
    sel_pcc = np.isfinite(pccs)
    all_sel = mask.astype(bool)
    overall_rmse = float(np.sqrt(np.mean((R[all_sel] - preds[all_sel]) ** 2)))
    return KPRSResult(
        per_drug_pcc=pccs,
        mean_pcc=float(np.mean(pccs[sel_pcc])),
        median_pcc=float(np.median(pccs[sel_pcc])),
        sigma_drug=float(np.std(pccs[sel_pcc])),
        sigma_seed=None,
        rmse=overall_rmse,
        per_drug_rmse=rmses,
        per_drug_spearman=sps,
        mean_spearman=float(np.mean(sps[np.isfinite(sps)])),
    )


def full_lodo_evaluation(Zc: np.ndarray, Zd: np.ndarray, R: np.ndarray,
                         mask: np.ndarray, rng: int = 0) -> tuple[KPRSResult, np.ndarray]:
    """Convenience: predict + score in one call."""
    preds, _ = predict_lodo(Zc, Zd, R, mask, rng=rng)
    return evaluate_lodo(R, mask, preds), preds
