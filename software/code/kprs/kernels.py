"""RBF-cosine kernels and product kernels for cell--drug pairs.

All embeddings are assumed L2-normalized (unit sphere). On the sphere the
RBF-cosine kernel coincides with a Gaussian RBF, hence it is positive
semi-definite (Bochner); the product kernel is PSD by the Schur product
theorem.
"""

from __future__ import annotations

import numpy as np


def normalize_rows(Z: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    """L2-normalize each row of Z."""
    Z = np.asarray(Z, dtype=np.float64)
    return Z / np.maximum(np.linalg.norm(Z, axis=1, keepdims=True), eps)


def cosine_similarity(Z1: np.ndarray, Z2: np.ndarray) -> np.ndarray:
    """Row-wise cosine similarity matrix between two embedding matrices."""
    return np.asarray(Z1) @ np.asarray(Z2).T


def rbf_cosine_kernel(Z1: np.ndarray, Z2: np.ndarray, sigma: float) -> np.ndarray:
    """K_tilde(z, z') = exp(-(1 - z^T z') / (2 sigma^2)).

    On unit vectors this equals exp(-||z - z'||^2 / (4 sigma^2)), the Gaussian
    RBF with bandwidth sigma * sqrt(2).
    """
    if sigma <= 0:
        raise ValueError("sigma must be positive")
    S = cosine_similarity(np.asarray(Z1, dtype=np.float64),
                          np.asarray(Z2, dtype=np.float64))
    return np.exp(-np.clip(1.0 - S, 0.0, None) / (2.0 * sigma * sigma))


def median_bandwidth(Z: np.ndarray, subsample: int | None = 2000,
                     rng: np.random.Generator | int | None = 0) -> float:
    """Median heuristic bandwidth (label-free).

    sigma = 0.5 * median{ 1 - z_i^T z_j } over off-diagonal pairs.
    Uses a random subsample of rows when the matrix is large.
    """
    Z = np.asarray(Z, dtype=np.float64)
    if subsample is not None and Z.shape[0] > subsample:
        rng = np.random.default_rng(rng)
        idx = rng.choice(Z.shape[0], size=subsample, replace=False)
        Z = Z[idx]
    S = cosine_similarity(Z, Z)
    iu = np.triu_indices_from(S, k=1)
    distances = np.clip(1.0 - S[iu], 0.0, None)
    return float(0.5 * np.median(distances))


def pathway_prior_matrix(pathways: np.ndarray | list,
                         unknown_labels: tuple[str, ...] =
                         ("", "unknown", "unclassified", "other")) -> np.ndarray:
    """Construct a PSD block pathway prior without grouping missing metadata.

    Known pathway labels form all-ones blocks.  Labels that do not identify a
    mechanism (``Unknown``, ``Unclassified``, ``Other``, or an empty string)
    receive only a diagonal self-match.  Consequently, an unseen drug with
    incomplete metadata falls back to chemistry rather than being treated as
    mechanistically identical to every other unclassified drug.
    """
    labels = np.asarray(pathways, dtype=object)
    normalized = np.asarray([str(x).strip().lower() for x in labels])
    known = ~np.isin(normalized, np.asarray(unknown_labels, dtype=object))
    prior = np.equal.outer(labels, labels) & np.logical_and.outer(known, known)
    np.fill_diagonal(prior, True)
    return prior.astype(np.float64)


def kernel_support_scores(K: np.ndarray) -> dict[str, np.ndarray]:
    """Label-free leave-one-entity support diagnostics for a Gram matrix.

    The diagonal is excluded.  ``nearest`` is the largest available kernel
    similarity, ``mass`` is average similarity, and ``effective_neighbors``
    is the inverse concentration of normalized similarities.
    """
    K = np.asarray(K, dtype=np.float64)
    if K.ndim != 2 or K.shape[0] != K.shape[1]:
        raise ValueError("K must be a square Gram matrix")
    off = K.copy()
    np.fill_diagonal(off, 0.0)
    total = off.sum(axis=1)
    sq_total = np.square(off).sum(axis=1)
    ess = np.divide(np.square(total), sq_total,
                    out=np.zeros_like(total), where=sq_total > 0)
    denom = max(1, K.shape[0] - 1)
    return {
        "nearest": off.max(axis=1),
        "mass": total / denom,
        "effective_neighbors": ess,
    }


def product_kernel_prediction(
    Kc: np.ndarray, Kd: np.ndarray,
    R_centered: np.ndarray, mask: np.ndarray,
    drug_means: np.ndarray,
) -> np.ndarray:
    """Vectorized (Kronecker) Nadaraya-Watson prediction.

    Rhat_all = (Kc @ R_centered @ Kd^T) / (Kc @ M @ Kd^T) + drug_means
    with elementwise division.
    """
    num = Kc @ R_centered @ Kd.T
    den = Kc @ mask @ Kd.T
    out = np.divide(num, den, out=np.zeros_like(num, dtype=np.float64),
                    where=den > 0)
    return out + drug_means[None, :]
