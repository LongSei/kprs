"""Exact XAI: representer weights, LOO sensitivity, counterfactual gradient,
and a true Lipschitz-based robustness certificate (plus PGD for comparison).

Convention: all functions take the *training* matrices explicitly
(Zd_tr, R_centered_tr, mask_tr are the columns actually used for estimation).
For LODO, the caller passes the matrices with the held-out drug column
removed. For warm-start explanation/certification, the caller passes the full
matrices.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .kernels import rbf_cosine_kernel


def _rbf_euclidean(z: np.ndarray, Z: np.ndarray, sigma: float) -> np.ndarray:
    """Gaussian RBF kappa(z, z_i) = exp(-||z - z_i||^2 / (4 sigma^2)).

    On unit vectors this equals the RBF-cosine kernel, and unlike the
    cosine form it has the exact gradient (z_i - z)/(2 sigma^2) kappa even
    when z leaves the sphere (needed for the counterfactual gradient).
    """
    z = np.asarray(z, dtype=np.float64)
    Z = np.asarray(Z, dtype=np.float64)
    sq = ((Z - z[None, :]) ** 2).sum(axis=1)
    return np.exp(-sq / (4.0 * sigma * sigma))


# --------------------------------------------------------------------------
# Representer decomposition
# --------------------------------------------------------------------------
def _gated(kd: np.ndarray, drug_gate: np.ndarray | None) -> np.ndarray:
    """Apply the query drug's pathway-gate row to its chemical weights.

    ``drug_gate`` holds ``H[j*, k]`` for the training drugs ``k``: one within a
    shared pathway and ``eps`` across pathways.  It does not depend on the cell
    embedding, so every gradient and Lipschitz expression below keeps its form
    and only the drug-side weights are rescaled.
    """
    if drug_gate is None:
        return kd
    gate = np.asarray(drug_gate, dtype=np.float64).ravel()
    if gate.shape != kd.shape:
        raise ValueError("drug_gate must have one entry per training drug")
    return kd * gate


def representer_weights(query_cell_idx: int, zd_query: np.ndarray,
                        Zc: np.ndarray, Zd_tr: np.ndarray, mask_tr: np.ndarray,
                        sigma_c: float, sigma_d: float,
                        drug_gate: np.ndarray | None = None
                        ) -> tuple[np.ndarray, np.ndarray, float]:
    """Exact convex-combination weights alpha_ik = K_ik / Z for a query pair.

    Args:
        query_cell_idx: index of the query cell in Zc.
        zd_query: L2-normalized query drug embedding.
        Zc, Zd_tr, mask_tr: cell embeddings, training drug embeddings and the
            observation mask of the training set.
        drug_gate: optional pathway-gate row over the training drugs, so the
            explanation describes the gated estimator rather than the
            chemistry-only one.
    Returns (K (n, m_tr), alpha, Z).
    """
    zc = Zc[query_cell_idx:query_cell_idx + 1]
    kc = _rbf_euclidean(zc[0], Zc, sigma_c)              # (n,)
    kd = _gated(rbf_cosine_kernel(zd_query[None, :], Zd_tr, sigma_d).ravel(),
                drug_gate)
    K = np.outer(kc, kd) * mask_tr                       # (n, m_tr)
    Z = float(K.sum())
    alpha = K / Z if Z > 0 else np.zeros_like(K)
    return K, alpha, Z


def loo_sensitivity(alpha_ik: float, R_ik: float, Rhat: float) -> float:
    """Exact change in prediction when one training pair is removed:
    Delta = alpha_ik (R_ik - Rhat) / (1 - alpha_ik)."""
    if alpha_ik >= 1.0:
        return float("inf")
    return float(alpha_ik * (R_ik - Rhat) / (1.0 - alpha_ik))


def affine_raw_response_coefficients(alpha: np.ndarray, mask: np.ndarray,
                                     beta: np.ndarray) -> np.ndarray:
    """Expand residual and offset weights into raw-response coefficients.

    If ``alpha`` are normalized pairwise residual weights and ``beta`` are
    normalized drug-offset weights, the returned ``gamma`` satisfies
    ``prediction = sum(gamma * R)`` on observed entries.  Coefficients sum to
    one but may be negative because per-drug centering is affine.
    """
    alpha = np.asarray(alpha, dtype=np.float64)
    mask = np.asarray(mask, dtype=np.float64)
    beta = np.asarray(beta, dtype=np.float64)
    if alpha.shape != mask.shape or beta.shape != (alpha.shape[1],):
        raise ValueError("incompatible alpha, mask, and beta shapes")
    counts = mask.sum(axis=0)
    centered_mass = alpha.sum(axis=0)
    correction = np.divide(beta - centered_mass, counts,
                           out=np.zeros_like(beta), where=counts > 0)
    return alpha + mask * correction[None, :]


def evidence_perturbation_radius(margin: float, gamma_preferred: np.ndarray,
                                 gamma_runner_up: np.ndarray) -> float:
    """Sharp ranking certificate for bounded raw-evidence perturbations.

    Under a simultaneous perturbation ``|delta R_ik| <= eta``, the ranking
    margin can decrease by at most
    ``eta * ||gamma_runner_up - gamma_preferred||_1``.  The returned radius is
    the largest certified ``eta`` for a positive margin.
    """
    if margin <= 0:
        return 0.0
    diff = np.asarray(gamma_runner_up) - np.asarray(gamma_preferred)
    scale = float(np.abs(diff).sum())
    return float("inf") if scale == 0 else float(margin / scale)


# --------------------------------------------------------------------------
# NW prediction and counterfactual gradient (correct 1/(2 sigma^2) prefactor)
# --------------------------------------------------------------------------
def nw_predict_query(z_query: np.ndarray, zd_query: np.ndarray,
                     Zc: np.ndarray, Zd_tr: np.ndarray,
                     R_centered_tr: np.ndarray, mask_tr: np.ndarray,
                     sigma_c: float, sigma_d: float,
                     drug_mean: float,
                     drug_gate: np.ndarray | None = None
                     ) -> tuple[float, np.ndarray]:
    """Rhat(z, d*) and its exact gradient w.r.t. the cell embedding z.

    grad = (1/Z) sum_i kappa_i(z) (z_i - z) / (2 sigma_c^2)
                    sum_k kappa_dk (R^norm_ik - Rhat_c(z) * M_ik)
    """
    z = np.asarray(z_query, dtype=np.float64)
    kd = _gated(rbf_cosine_kernel(zd_query[None, :], Zd_tr, sigma_d).ravel(),
                drug_gate)
    kc = _rbf_euclidean(z, Zc, sigma_c)
    K = np.outer(kc, kd) * mask_tr
    Z = float(K.sum())
    if Z <= 0:
        return drug_mean, np.zeros_like(z)
    Rhat_c = float((K * R_centered_tr).sum() / Z)
    a = (R_centered_tr * kd[None, :]).sum(axis=1)        # (n,)
    b = (mask_tr * kd[None, :]).sum(axis=1)              # (n,)
    resid = a - Rhat_c * b
    grad = (kc * resid)[:, None] * (Zc - z[None, :])
    grad = grad.sum(axis=0) / (2.0 * sigma_c * sigma_c * Z)
    return float(Rhat_c + drug_mean), grad


def pgd_counterfactual(z_query: np.ndarray, zd1: np.ndarray, zd2: np.ndarray,
                       Zc: np.ndarray, Zd_tr: np.ndarray,
                       R_centered_tr: np.ndarray, mask_tr: np.ndarray,
                       sigma_c: float, sigma_d: float,
                       drug_mean1: float, drug_mean2: float,
                       eps: float = 2.0, eta: float = 0.05, T: int = 200,
                       lower_is_better: bool = False,
                       gate1: np.ndarray | None = None,
                       gate2: np.ndarray | None = None,
                       seed: int = 0) -> dict:
    """PGD search for the smallest perturbation flipping drug d1 vs d2.

    Returns dict with flipped, delta_norm, margin, n_iter.
    """
    z = np.asarray(z_query, dtype=np.float64).copy()
    delta = np.zeros_like(z)
    result = {"flipped": False, "delta_norm": np.nan, "margin": np.nan,
              "n_iter": T}
    for t in range(T):
        z = np.asarray(z_query) + delta
        r1, g1 = nw_predict_query(z, zd1, Zc, Zd_tr, R_centered_tr, mask_tr,
                                  sigma_c, sigma_d, drug_mean1, gate1)
        r2, g2 = nw_predict_query(z, zd2, Zc, Zd_tr, R_centered_tr, mask_tr,
                                  sigma_c, sigma_d, drug_mean2, gate2)
        if lower_is_better:
            margin, g = r2 - r1, g2 - g1
        else:
            margin, g = r1 - r2, g1 - g2
        if margin <= 0:
            result.update(flipped=True, delta_norm=float(np.linalg.norm(delta)),
                          margin=float(margin), n_iter=t + 1)
            break
        gn = np.linalg.norm(g)
        if gn < 1e-12:
            break
        delta = delta - eta * g / gn
        dn = np.linalg.norm(delta)
        if dn > eps:
            delta = delta * (eps / dn)
    return result


# --------------------------------------------------------------------------
# True Lipschitz certificate
# --------------------------------------------------------------------------
@dataclass
class LipschitzCert:
    certified_radius: float      # largest certified ball radius (no flip)
    lipschitz: float             # local Lipschitz constant used
    margin: float                # predicted margin at query
    flipped_by_pgd: bool
    pgd_radius: float


def _nw_lipschitz_bound(z_query: np.ndarray, zd_query: np.ndarray,
                        Zc: np.ndarray, Zd_tr: np.ndarray,
                        R_centered_tr: np.ndarray, mask_tr: np.ndarray,
                        sigma_c: float, sigma_d: float,
                        r: float,
                        drug_gate: np.ndarray | None = None) -> float:
    """Valid Lipschitz constant of Rhat_centered(., d*) on the ball B(z, r).

    For z in B(z_query, r),
      ||grad Rhat(z)||
        = || (1/Z) sum_i kappa_i(z) (z_i - z)/(2 sigma^2) (a_i - Rhat_c(z) b_i) ||
        <= (1/(2 sigma^2)) * max_i [ ||z_i - z|| * C_i / b_i ]
    with C_i = max(|a_i - b_i m_min|, |a_i - b_i m_max|), because Rhat_c(z) is
    always a convex combination of centered responses in [m_min, m_max], and
    (sum w_i c_i)/(sum w_i b_i) <= max_i c_i/b_i for w_i, b_i >= 0.
    """
    kd = _gated(rbf_cosine_kernel(zd_query[None, :], Zd_tr, sigma_d).ravel(),
                drug_gate)
    a = (R_centered_tr * kd[None, :]).sum(axis=1)
    b = (mask_tr * kd[None, :]).sum(axis=1)
    valid = b > 1e-12
    if not valid.any():
        return 0.0
    m_min = float(R_centered_tr.min())
    m_max = float(R_centered_tr.max())
    C = np.maximum(np.abs(a - b * m_min), np.abs(a - b * m_max))
    dist = np.linalg.norm(Zc - np.asarray(z_query)[None, :], axis=1)
    D = dist + r                                # ||z_i - z|| <= dist_i + r
    ratio = (D[valid] * C[valid]) / b[valid]
    return float(ratio.max() / (2.0 * sigma_c * sigma_c))


def lipschitz_certificate(z_query: np.ndarray, zd1: np.ndarray, zd2: np.ndarray,
                          Zc: np.ndarray, Zd_tr: np.ndarray,
                          R_centered_tr: np.ndarray, mask_tr: np.ndarray,
                          sigma_c: float, sigma_d: float,
                          drug_mean1: float, drug_mean2: float,
                          max_radius: float = 2.0, n_iter: int = 30,
                          pgd: bool = True,
                          lower_is_better: bool = False,
                          gate1: np.ndarray | None = None,
                          gate2: np.ndarray | None = None,
                          seed: int = 0) -> LipschitzCert:
    """True certificate: no perturbation within `certified_radius` flips the
    ranking of preferred drug d1 against d2.  The positive margin is
    ``Rhat(d2)-Rhat(d1)`` when lower is better and the reverse otherwise.  It
    is Lipschitz with constant L1(r) + L2(r) on B(z_query, r); if the margin
    exceeds r times this constant, the ranking is certified on the ball.
    """
    r1, _ = nw_predict_query(z_query, zd1, Zc, Zd_tr, R_centered_tr, mask_tr,
                             sigma_c, sigma_d, drug_mean1, gate1)
    r2, _ = nw_predict_query(z_query, zd2, Zc, Zd_tr, R_centered_tr, mask_tr,
                             sigma_c, sigma_d, drug_mean2, gate2)
    margin = (r2 - r1) if lower_is_better else (r1 - r2)
    if margin <= 0:
        return LipschitzCert(0.0, 0.0, float(margin), False, 0.0)

    lo, hi = 0.0, max_radius
    L = 0.0
    for _ in range(n_iter):
        mid = 0.5 * (lo + hi)
        L = (_nw_lipschitz_bound(z_query, zd1, Zc, Zd_tr, R_centered_tr,
                                 mask_tr, sigma_c, sigma_d, mid, gate1) +
             _nw_lipschitz_bound(z_query, zd2, Zc, Zd_tr, R_centered_tr,
                                 mask_tr, sigma_c, sigma_d, mid, gate2))
        if L <= 0:
            return LipschitzCert(max_radius, L, float(margin), False, 0.0)
        if margin > mid * L:
            lo = mid
        else:
            hi = mid
    certified = lo

    pgd_radius, flipped = float("nan"), False
    if pgd:
        pg = pgd_counterfactual(z_query, zd1, zd2, Zc, Zd_tr, R_centered_tr,
                                mask_tr, sigma_c, sigma_d, drug_mean1,
                                drug_mean2, eps=max_radius,
                                lower_is_better=lower_is_better,
                                gate1=gate1, gate2=gate2, seed=seed)
        flipped, pgd_radius = pg["flipped"], pg["delta_norm"]

    return LipschitzCert(certified, L, float(margin), flipped, pgd_radius)
