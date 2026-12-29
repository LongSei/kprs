"""Nonparametric dyadic baselines and trained-head baselines.

All baselines use the *same* frozen embeddings and the same LODO protocol,
changing only the estimator, so the effect of "removing the trained head" is
isolated.
"""

from __future__ import annotations

import numpy as np

from .kernels import rbf_cosine_kernel
from .nw import center_per_drug


def _lodo_inds(m: int) -> list[tuple[np.ndarray, int]]:
    return [(np.arange(m) != j, j) for j in range(m)]


def _prepare(R: np.ndarray, mask: np.ndarray, other: np.ndarray):
    Rc, means = center_per_drug(R[:, other], mask[:, other])
    return Rc, means


# --------------------------------------------------------------------------
# Nonparametric dyadic baselines (zero training)
# --------------------------------------------------------------------------
def baseline_cell_mean(R: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Cell-mean-only baseline: predict each held-out drug's response for a
    cell as that cell's mean response over all OTHER drugs (legitimate LODO,
    no test-drug leakage)."""
    n, m = R.shape
    preds = np.full((n, m), np.nan)
    for j in range(m):
        other = np.flatnonzero(np.arange(m) != j)
        den = mask[:, other].sum(axis=1)
        preds[:, j] = np.where(
            den > 0, (R[:, other] * mask[:, other]).sum(axis=1) / den, np.nan)
    return preds


def baseline_drug_mean(R: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Drug-mean-only baseline: constant prediction equal to the global mean
    of all training observations (cold-start drugs have no own mean)."""
    n, m = R.shape
    global_mean = float(R[mask.astype(bool)].mean()) if mask.sum() else 0.0
    return np.full((n, m), global_mean)


def baseline_pathway_cell_mean(R: np.ndarray, mask: np.ndarray,
                               pathway_ids: list) -> np.ndarray:
    """Pathway-matched cell-mean: predict a held-out drug's response as the
    cell's mean response over training drugs in the same target pathway
    (falls back to all training drugs if fewer than 5 same-pathway drugs)."""
    n, m = R.shape
    preds = np.full((n, m), np.nan)
    for j in range(m):
        pw = pathway_ids[j]
        same = [k for k in range(m) if k != j and pathway_ids[k] == pw]
        if len(same) >= 5:
            other = np.array(same)
        else:
            other = np.flatnonzero(np.arange(m) != j)
        den = mask[:, other].sum(axis=1)
        preds[:, j] = np.where(den > 0,
                               (R[:, other] * mask[:, other]).sum(axis=1) / den,
                               np.nan)
    return preds


def baseline_drug_knn(Zd: np.ndarray, R: np.ndarray, mask: np.ndarray,
                      k: int = 20) -> tuple[np.ndarray, list]:
    """Drug-similarity-weighted k-NN (DSWNN): for each query cell, predict
    the weighted mean of that cell's responses to the k nearest training
    drugs."""
    from sklearn.neighbors import NearestNeighbors
    n, m = R.shape
    preds = np.full((n, m), np.nan)
    Zd_n = Zd / np.maximum(np.linalg.norm(Zd, axis=1, keepdims=True), 1e-12)
    for j in range(m):
        other = np.flatnonzero(np.arange(m) != j)
        nn = NearestNeighbors(n_neighbors=min(k, len(other)),
                              metric="cosine").fit(Zd_n[other])
        dist, idx = nn.kneighbors(Zd_n[j:j + 1])
        w = np.exp(-dist[0] / max(np.median(dist[0]), 1e-12))
        w = w / max(w.sum(), 1e-12)
        cols = other[idx[0]]                        # original drug columns
        Msub = mask[:, cols]
        num = (R[:, cols] * Msub) @ w
        den = Msub @ w
        preds[:, j] = np.where(den > 0, num / np.maximum(den, 1e-12), np.nan)
    return preds, []


def baseline_two_way_knn(Zc: np.ndarray, Zd: np.ndarray, R: np.ndarray,
                         mask: np.ndarray, k: int = 20) -> np.ndarray:
    """Two-way k-NN: average centered responses over k nearest cells and k
    nearest drugs of each query pair (LODO for the drug dimension)."""
    from sklearn.neighbors import NearestNeighbors
    n, m = R.shape
    preds = np.full((n, m), np.nan)
    Zc_n = Zc / np.maximum(np.linalg.norm(Zc, axis=1, keepdims=True), 1e-12)
    Zd_n = Zd / np.maximum(np.linalg.norm(Zd, axis=1, keepdims=True), 1e-12)
    nn_c = NearestNeighbors(n_neighbors=min(k, n), metric="cosine").fit(Zc_n)
    for j in range(m):
        other = np.arange(m) != j
        Rc, means = _prepare(R, mask, other)
        nn_d = NearestNeighbors(n_neighbors=min(k, len(other)),
                                metric="cosine").fit(Zd_n[other])
        _, didx = nn_d.kneighbors(Zd_n[j:j + 1])
        # aggregate over k nearest cells of each query cell
        for i in range(n):
            _, cidx = nn_c.kneighbors(Zc_n[i:i + 1])
            preds[i, j] = float(Rc[cidx[0]][:, didx[0]].mean()) + means[didx[0]].mean()
    return preds


def baseline_nw_features(Zc_feat: np.ndarray, Zd_feat: np.ndarray,
                         R: np.ndarray, mask: np.ndarray,
                         sigma_c: float, sigma_d: float) -> np.ndarray:
    """NW with arbitrary (precomputed) cell and drug features (e.g. PCA+ECFP4)."""
    n, m = R.shape
    preds = np.full((n, m), np.nan)
    for j in range(m):
        other = np.arange(m) != j
        Rc, means = _prepare(R, mask, other)
        w = rbf_cosine_kernel(Zd_feat[j:j + 1], Zd_feat[other], sigma_d).ravel()
        wsum = w.sum()
        mu_hat = float(w @ means / wsum) if wsum > 0 else float(means.mean())
        Kc = rbf_cosine_kernel(Zc_feat, Zc_feat, sigma_c)
        num = Kc @ Rc @ w
        den = Kc @ mask[:, other] @ w
        out = np.divide(num, den, out=np.zeros_like(num), where=den > 0)
        preds[:, j] = out + mu_hat
    return preds


def baseline_kernel_ridge(Zc: np.ndarray, Zd: np.ndarray, R: np.ndarray,
                          mask: np.ndarray, sigma_c: float, sigma_d: float,
                          lam: float = 0.01) -> np.ndarray:
    """Product-kernel ridge regression (KronRLS-style) under LODO."""
    n, m = R.shape
    preds = np.full((n, m), np.nan)
    Kc = rbf_cosine_kernel(Zc, Zc, sigma_c)
    for j in range(m):
        other = np.arange(m) != j
        Rc, means = _prepare(R, mask, other)
        Kd = rbf_cosine_kernel(Zd[other], Zd[other], sigma_d)
        Kd_inv = np.linalg.solve(Kd + lam * np.eye(Kd.shape[0]), Rc.T)
        # prediction for held-out drug: k_d*^T @ A @ Kc, A = Kd^-1 Rc^T
        kd_new = rbf_cosine_kernel(Zd[j:j + 1], Zd[other], sigma_d).ravel()
        w = rbf_cosine_kernel(Zd[j:j + 1], Zd[other], sigma_d).ravel()
        wsum = w.sum()
        mu_hat = float(w @ means / wsum) if wsum > 0 else float(means.mean())
        # A: (m_other, n) = Kd^{-1} Rc^T -> preds for all cells = (kd_new @ A)^T
        A = Kd_inv  # (m_other, n)
        preds[:, j] = (kd_new @ A) + mu_hat
    return preds


def baseline_two_step_krr_group(
    Kc: np.ndarray,
    Kd: np.ndarray,
    R: np.ndarray,
    mask: np.ndarray,
    held_out_drug_idx: np.ndarray,
    lambda_cell: float,
    lambda_drug: float,
    cell_eigendecomposition: tuple[np.ndarray, np.ndarray] | None = None,
) -> np.ndarray:
    """Two-step KRR for a strict held-out group of drug tasks.

    This implements the separable cell/task smoother
    ``Kc(Kc+lc I)^-1 Y (Kd+ld I)^-1 kd_*``.  Missing centered responses are
    imputed by zero, i.e. by the observed training-drug mean, and this choice
    is reported explicitly by the experiment script.  Hyperparameters must be
    selected using training drugs only.
    """
    Kc = np.asarray(Kc, dtype=np.float64)
    Kd = np.asarray(Kd, dtype=np.float64)
    R = np.asarray(R, dtype=np.float64)
    mask = np.asarray(mask, dtype=np.float64)
    n, m = R.shape
    held_out = np.zeros(m, dtype=bool)
    held_out[np.asarray(held_out_drug_idx, dtype=int)] = True
    train = ~held_out
    if lambda_cell <= 0 or lambda_drug <= 0:
        raise ValueError("two-step KRR regularization must be positive")

    Rc, means = center_per_drug(R[:, train], mask[:, train])
    if cell_eigendecomposition is None:
        evals, evecs = np.linalg.eigh(Kc)
    else:
        evals, evecs = cell_eigendecomposition
    shrink = np.clip(evals, 0.0, None) / (
        np.clip(evals, 0.0, None) + lambda_cell)
    smooth_R = evecs @ (shrink[:, None] * (evecs.T @ Rc))

    K_train = Kd[np.ix_(train, train)]
    K_cross = Kd[np.ix_(train, held_out)]
    task_weights = np.linalg.solve(
        K_train + lambda_drug * np.eye(K_train.shape[0]), K_cross)
    centered = smooth_R @ task_weights

    global_mean = float(np.mean(means))
    mean_weights = np.linalg.solve(
        K_train + lambda_drug * np.eye(K_train.shape[0]), K_cross)
    offsets = global_mean + (means - global_mean) @ mean_weights

    preds = np.full((n, m), np.nan, dtype=np.float64)
    preds[:, held_out] = centered + offsets[None, :]
    return preds


# --------------------------------------------------------------------------
# Trained-head baselines (the memorization trap control)
# --------------------------------------------------------------------------
def _concat_features(Zc: np.ndarray, Zd: np.ndarray,
                     drug_idx: int | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Build training pairs X = [z_cell, z_drug] for all observed pairs."""
    n, m = Zc.shape[0], Zd.shape[0]
    pairs = np.array([(i, k) for i in range(n) for k in range(m)])
    X = np.hstack([Zc[pairs[:, 0]], Zd[pairs[:, 1]]])
    if drug_idx is None:
        return X, pairs
    return X, pairs


def baseline_trained_head(Zc: np.ndarray, Zd: np.ndarray, R: np.ndarray,
                          mask: np.ndarray, model: str = "ridge",
                          alpha: float = 1.0, hidden: tuple = (256, 128),
                          max_iter: int = 400, seed: int = 0) -> np.ndarray:
    """A fusion head *trained on IC50* over the frozen embeddings, under LODO.

    This is the key control: identical features to K-PRS, only difference is
    that parameters are fit to IC50 labels. model in {'ridge', 'mlp'}.
    """
    n, m = R.shape
    preds = np.full((n, m), np.nan)
    for j in range(m):
        other = np.flatnonzero(np.arange(m) != j)
        pairs = [(i, k) for k in other for i in range(n) if mask[i, k]]
        if len(pairs) < 10:
            continue
        Xtr = np.hstack([Zc[[p[0] for p in pairs]],
                         Zd[[p[1] for p in pairs]]])
        ytr = np.array([R[i, k] for i, k in pairs])
        if model == "ridge":
            from sklearn.linear_model import Ridge
            est = Ridge(alpha=alpha)
        elif model == "mlp":
            from sklearn.neural_network import MLPRegressor
            est = MLPRegressor(hidden_layer_sizes=hidden, alpha=alpha,
                               max_iter=max_iter, random_state=seed,
                               early_stopping=False)
        else:
            raise ValueError(model)
        est.fit(Xtr, ytr)
        for i in range(n):
            if mask[i, j]:
                preds[i, j] = est.predict(
                    np.hstack([Zc[i], Zd[j]])[None, :])[0]
    return preds
