"""Metrics, bootstrap CIs, and paired significance tests."""

from __future__ import annotations

import numpy as np


def pearson(y_true: np.ndarray, y_pred: np.ndarray) -> float:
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


def bootstrap_ci(x: np.ndarray, n_boot: int = 2000, alpha: float = 0.05,
                 seed: int = 0) -> tuple[float, float]:
    """Bootstrap CI (percentile) for the mean of x."""
    x = np.asarray(x, dtype=np.float64)
    x = x[np.isfinite(x)]
    rng = np.random.default_rng(seed)
    means = np.array([rng.choice(x, size=x.size, replace=True).mean()
                      for _ in range(n_boot)])
    return float(np.quantile(means, alpha / 2)), float(np.quantile(means, 1 - alpha / 2))


def paired_wilcoxon(a: np.ndarray, b: np.ndarray) -> dict:
    """Paired Wilcoxon signed-rank test (two-sided) between matched arrays."""
    from scipy.stats import wilcoxon
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    keep = np.isfinite(a) & np.isfinite(b)
    a, b = a[keep], b[keep]
    if a.size == 0:
        return {"statistic": np.nan, "p": np.nan, "n": 0}
    res = wilcoxon(a, b, alternative="two-sided", zero_method="wilcox")
    return {"statistic": float(res.statistic), "p": float(res.pvalue), "n": int(a.size)}


def per_drug_metrics(R: np.ndarray, mask: np.ndarray, preds: np.ndarray,
                     metric: str = "pearson") -> np.ndarray:
    """Per-drug metric vector (nan where degenerate)."""
    n, m = R.shape
    out = np.full(m, np.nan)
    for j in range(m):
        sel = mask[:, j].astype(bool)
        if sel.sum() < 2:
            continue
        if metric == "pearson":
            out[j] = pearson(R[sel, j], preds[sel, j])
        elif metric == "spearman":
            out[j] = spearman(R[sel, j], preds[sel, j])
        elif metric == "rmse":
            out[j] = float(np.sqrt(np.mean((R[sel, j] - preds[sel, j]) ** 2)))
        else:
            raise ValueError(metric)
    return out


def drug_novelty(Zd: np.ndarray, train_idx: np.ndarray) -> np.ndarray:
    """Minimum cosine distance of each drug to the training set:
    d_min(d*) = min_k { 1 - z_d*^T z_dk }."""
    S = Zd @ Zd.T
    D = np.clip(1.0 - S, 0.0, None)
    # For each drug, min distance to training drugs (excluding itself)
    nov = np.full(Zd.shape[0], np.nan)
    for j in range(Zd.shape[0]):
        others = [k for k in train_idx if k != j]
        if others:
            nov[j] = D[j, others].min()
    return nov


def cold_start_eauc(R: np.ndarray, mask: np.ndarray, preds: np.ndarray) -> dict:
    """Cold-start adaptation of eccentricity AUC for column holdout.

    Standard EAUC needs a training mean for both members of every test dyad,
    which is undefined for a completely unseen drug.  Here the deployable
    LODO cell-mean prior replaces the dyadic mean: for each observed pair,
    eccentricity is ``|R_ij - mean(R_i,-j)|``.  The error--eccentricity curve
    is integrated and normalized by the squared observed response range.
    Lower values indicate less error concentrated in eccentric responses.
    """
    R = np.asarray(R, dtype=np.float64)
    mask = np.asarray(mask, dtype=bool)
    preds = np.asarray(preds, dtype=np.float64)
    eccentricity, error = [], []
    m = R.shape[1]
    for j in range(m):
        other = np.arange(m) != j
        denom = mask[:, other].sum(axis=1)
        cell_mean = np.divide((R[:, other] * mask[:, other]).sum(axis=1),
                              denom, out=np.full(R.shape[0], np.nan),
                              where=denom > 0)
        sel = mask[:, j] & np.isfinite(preds[:, j]) & np.isfinite(cell_mean)
        eccentricity.append(np.abs(R[sel, j] - cell_mean[sel]))
        error.append(np.abs(preds[sel, j] - R[sel, j]))
    ecc = np.concatenate(eccentricity)
    err = np.concatenate(error)
    order = np.argsort(ecc, kind="stable")
    ecc, err = ecc[order], err[order]
    observed = R[mask]
    response_range = float(observed.max() - observed.min())
    area = float(np.trapezoid(err, ecc))
    score = area / (response_range * response_range)
    quantiles = np.quantile(ecc, [0.25, 0.5, 0.75])
    bins = np.digitize(ecc, quantiles, right=True)
    quartile_mae = [float(np.mean(err[bins == q])) for q in range(4)]
    return {
        "cs_eauc": float(score),
        "n": int(ecc.size),
        "response_range": response_range,
        "eccentricity_quartile_mae": quartile_mae,
    }
