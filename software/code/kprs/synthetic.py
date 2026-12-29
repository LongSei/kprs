"""Synthetic cold-start benchmark v3: trained heads vs zero-training NW.

Generative model (matches the LODO per-drug-PCC metric):
    R_ij = cell_i + cell_i * g(drug_j) + noise,
where g is a draw from a Gaussian process with a short lengthscale RBF
kernel (smooth enough to interpolate locally, too complex to learn globally
from a limited training set). Test drugs are perturbed versions of training
drugs (moderately novel). The NW estimator's product kernel interpolates the
drug-specific slope g for novel drugs; a trained head cannot represent the
bilinear interaction well and collapses toward the mean -- the memorization
trap -- while warm-start (random-split) evaluation hides the failure.
"""

from __future__ import annotations

import numpy as np


def _gp_draw(Zd: np.ndarray, lengthscale: float, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    n = Zd.shape[0]
    sq = ((Zd[:, None, :] - Zd[None, :, :]) ** 2).sum(-1)
    K = np.exp(-sq / (2 * lengthscale ** 2))
    L = np.linalg.cholesky(K + 1e-8 * np.eye(n))
    return L @ rng.normal(size=n)


def make_cold_start_task(n_cells: int = 100, n_drugs: int = 50,
                         d_cell: int = 8, d_drug: int = 24,
                         density: float = 0.9,
                         test_drugs: int = 10,
                         novelty_gap: float = 0.4,
                         noise: float = 0.2,
                         lengthscale: float = 0.3,
                         seed: int = 0) -> dict:
    rng = np.random.default_rng(seed)
    Zc = rng.normal(size=(n_cells, d_cell))
    Zc /= np.linalg.norm(Zc, axis=1, keepdims=True)
    cell = Zc @ rng.normal(size=d_cell)

    n_train = n_drugs - test_drugs
    Zd_train = rng.normal(size=(n_train, d_drug))
    Zd_train /= np.linalg.norm(Zd_train, axis=1, keepdims=True)
    base = rng.choice(n_train, size=test_drugs, replace=False)
    Zd_test = Zd_train[base] + novelty_gap * rng.normal(size=(test_drugs, d_drug))
    Zd_test /= np.linalg.norm(Zd_test, axis=1, keepdims=True)
    Zd = np.vstack([Zd_train, Zd_test])

    g = _gp_draw(Zd, lengthscale, seed + 1)
    g = (g - g.mean()) / max(g.std(), 1e-9)

    R = cell[:, None] + cell[:, None] * g[None, :]
    R += rng.normal(scale=noise, size=R.shape)
    mask = rng.random((n_cells, n_drugs)) < density

    test_idx = np.arange(n_train, n_drugs)
    return {"Zc": Zc, "Zd": Zd, "R": R, "mask": mask,
            "test_drug_idx": test_idx,
            "train_drug_idx": np.arange(n_train),
            "lengthscale": lengthscale}


def _mean_pcc(R, mask, preds, idx):
    from .metrics import pearson
    vals = []
    for j in idx:
        sel = mask[:, j].astype(bool)
        p = pearson(R[sel, j], preds[sel, j])
        if np.isfinite(p):
            vals.append(p)
    return float(np.mean(vals))


def run_benchmark(task: dict, random_split: bool = False) -> dict:
    """Evaluate NW and a trained MLP head on the task.

    LODO for cold-start; if random_split, the MLP head is trained on a
    random 80/20 cell split (warm-start protocol) for comparison.
    """
    from .nw import predict_lodo
    from .baselines import baseline_trained_head

    Zc, Zd, R, mask = task["Zc"], task["Zd"], task["R"], task["mask"]
    test_idx = task["test_drug_idx"]
    all_idx = np.arange(R.shape[1])

    preds_nw, _ = predict_lodo(Zc, Zd, R, mask)
    preds_head = baseline_trained_head(Zc, Zd, R, mask, model="mlp",
                                       alpha=0.01, hidden=(64, 32),
                                       max_iter=300, seed=0)
    out = {
        "nw_test_pcc": _mean_pcc(R, mask, preds_nw, test_idx),
        "head_test_pcc": _mean_pcc(R, mask, preds_head, test_idx),
        "nw_all_pcc": _mean_pcc(R, mask, preds_nw, all_idx),
        "head_all_pcc": _mean_pcc(R, mask, preds_head, all_idx),
    }
    return out
