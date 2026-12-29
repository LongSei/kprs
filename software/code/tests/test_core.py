"""Unit tests for the K-PRS core library (synthetic-data only)."""

import numpy as np
import pytest

from kprs.kernels import (kernel_support_scores, median_bandwidth,
                          normalize_rows, pathway_prior_matrix,
                          rbf_cosine_kernel)
from kprs.nw import (center_per_drug, evaluate_lodo, predict_lodo,
                     predict_drug_group_holdout, predict_warm)
from kprs.xai import (nw_predict_query, loo_sensitivity, representer_weights,
                      affine_raw_response_coefficients,
                      evidence_perturbation_radius, lipschitz_certificate,
                      pgd_counterfactual)
from kprs.conformal import (evaluate_conformal, evaluate_group_conformal,
                            evaluate_quantile_group_conformal)
from kprs.metrics import cold_start_eauc
from kprs.synthetic import make_cold_start_task
from kprs.baselines import baseline_two_step_krr_group


@pytest.fixture
def small_task():
    return make_cold_start_task(n_cells=40, n_drugs=20, test_drugs=4,
                                noise=0.1, seed=42)


def test_normalize_rows():
    Z = np.array([[3.0, 4.0], [0.0, 2.0]])
    Zn = normalize_rows(Z)
    assert np.allclose(np.linalg.norm(Zn, axis=1), 1.0)


def test_rbf_cosine_equals_rbf_on_sphere():
    rng = np.random.default_rng(0)
    Z = normalize_rows(rng.normal(size=(10, 8)))
    sigma = 0.3
    K = rbf_cosine_kernel(Z, Z, sigma)
    sq = ((Z[:, None, :] - Z[None, :, :]) ** 2).sum(-1)
    K_rbf = np.exp(-sq / (4 * sigma ** 2))
    assert np.allclose(K, K_rbf, atol=1e-10)


def test_psd_gram():
    rng = np.random.default_rng(1)
    Z = normalize_rows(rng.normal(size=(15, 6)))
    K = rbf_cosine_kernel(Z, Z, 0.4)
    assert np.all(np.linalg.eigvalsh(K) > -1e-8)


def test_median_bandwidth_positive():
    rng = np.random.default_rng(2)
    Z = normalize_rows(rng.normal(size=(30, 5)))
    assert median_bandwidth(Z) > 0


def test_pathway_prior_does_not_group_unknown_labels():
    P = pathway_prior_matrix(["MAPK", "MAPK", "Unknown", "Unknown", "Other"])
    assert P[0, 1] == 1
    assert P[2, 3] == 0
    assert P[2, 2] == 1
    assert np.linalg.eigvalsh(P).min() >= -1e-12


def test_kernel_support_scores_exclude_diagonal():
    K = np.array([[1.0, 0.5, 0.0], [0.5, 1.0, 0.25], [0.0, 0.25, 1.0]])
    support = kernel_support_scores(K)
    assert np.allclose(support["nearest"], [0.5, 0.5, 0.25])
    assert np.all(support["effective_neighbors"] >= 1.0)


def test_center_per_drug():
    R = np.array([[1.0, 2.0], [3.0, 6.0], [5.0, 10.0]])
    mask = np.ones_like(R)
    Rc, means = center_per_drug(R, mask)
    assert np.allclose(means, [3.0, 6.0])
    assert np.allclose(Rc.mean(axis=0), 0.0, atol=1e-12)  # column-centered


def test_lodo_recovers_smooth_signal():
    task = make_cold_start_task(n_cells=80, n_drugs=30, test_drugs=6,
                                noise=0.0, seed=7)
    preds, sigmas = predict_lodo(task["Zc"], task["Zd"], task["R"], task["mask"])
    res = evaluate_lodo(task["R"], task["mask"], preds)
    assert np.isfinite(preds).all()
    assert res.mean_pcc > 0.3  # NW interpolates the smooth signal


def test_kronecker_matches_naive(small_task):
    task = small_task
    Zc, Zd, R, mask = task["Zc"], task["Zd"], task["R"], task["mask"]
    j = 3
    other = np.arange(Zd.shape[0]) != j
    Rc, means = center_per_drug(R[:, other], mask[:, other])
    sigma_c = median_bandwidth(Zc)
    sigma_d = median_bandwidth(Zd[other])
    Kc = rbf_cosine_kernel(Zc, Zc, sigma_c)
    w = rbf_cosine_kernel(Zd[j:j + 1], Zd[other], sigma_d).ravel()
    mu = float(w @ means / w.sum())
    kronecker = Kc @ Rc @ w / (Kc @ mask[:, other] @ w) + mu
    preds, _ = predict_lodo(Zc, Zd, R, mask)
    assert np.allclose(preds[:, j], kronecker, atol=1e-8)


def test_vectorized_warm_matches_query(small_task):
    task = small_task
    Zc, Zd, R, mask = task["Zc"], task["Zd"], task["R"], task["mask"]
    sigmas = (0.3, 0.3)
    warm, _ = predict_warm(Zc, Zd, R, mask, sigmas=sigmas)
    Rc, means = center_per_drug(R, mask)
    scalar, _ = nw_predict_query(Zc[4], Zd[7], Zc, Zd, Rc, mask,
                                 *sigmas, float(means[7]))
    assert np.isclose(warm[4, 7], scalar, atol=1e-10)


def test_group_holdout_excludes_all_group_labels(small_task):
    task = small_task
    held = np.array([1, 4, 7])
    preds, _ = predict_drug_group_holdout(
        task["Zc"], task["Zd"], task["R"], task["mask"], held,
        sigmas=(0.3, 0.3))
    perturbed = task["R"].copy()
    perturbed[:, held] += 1000.0
    preds_perturbed, _ = predict_drug_group_holdout(
        task["Zc"], task["Zd"], perturbed, task["mask"], held,
        sigmas=(0.3, 0.3))
    assert np.allclose(preds[:, held], preds_perturbed[:, held])


def test_two_step_krr_group_excludes_all_group_labels(small_task):
    task = small_task
    Kc = rbf_cosine_kernel(task["Zc"], task["Zc"], 0.3)
    Kd = rbf_cosine_kernel(task["Zd"], task["Zd"], 0.3)
    held = np.array([2, 5])
    args = (Kc, Kd, task["R"], task["mask"], held, 0.1, 0.1)
    pred = baseline_two_step_krr_group(*args)
    changed = task["R"].copy()
    changed[:, held] -= 999.0
    pred_changed = baseline_two_step_krr_group(
        Kc, Kd, changed, task["mask"], held, 0.1, 0.1)
    assert np.allclose(pred[:, held], pred_changed[:, held])


def test_representer_weights_sum_to_one(small_task):
    task = small_task
    Zc, Zd, mask = task["Zc"], task["Zd"], task["mask"]
    j = 2
    other = np.arange(Zd.shape[0]) != j
    _, alpha, Z = representer_weights(0, Zd[j], Zc, Zd[other],
                                      mask[:, other], 0.3, 0.3)
    assert np.isclose(alpha.sum(), 1.0)
    assert alpha.min() >= 0


def test_pathway_gate_reaches_the_audit_layer(small_task):
    """The audit layer must be able to describe the gated estimator.

    Without a gate every audited quantity silently describes the
    chemistry-only ablation instead of the reported model, so this pins both
    directions: an all-ones gate changes nothing, and a real gate does.
    """
    task = small_task
    Zc, Zd, R, mask = task["Zc"], task["Zd"], task["R"], task["mask"]
    m = Zd.shape[0]
    j = 2
    other = np.arange(m) != j
    labels = np.array(["a" if k % 2 else "b" for k in range(m)], dtype=object)
    prior = np.equal.outer(labels, labels).astype(float)
    gate = prior + 0.02 * (1.0 - prior)

    _, alpha_plain, _ = representer_weights(0, Zd[j], Zc, Zd[other],
                                            mask[:, other], 0.3, 0.3)
    _, alpha_ones, _ = representer_weights(
        0, Zd[j], Zc, Zd[other], mask[:, other], 0.3, 0.3,
        drug_gate=np.ones(int(other.sum())))
    _, alpha_gated, _ = representer_weights(
        0, Zd[j], Zc, Zd[other], mask[:, other], 0.3, 0.3,
        drug_gate=gate[j][other])
    assert np.allclose(alpha_plain, alpha_ones)
    assert not np.allclose(alpha_plain, alpha_gated)
    assert np.isclose(alpha_gated.sum(), 1.0)
    assert alpha_gated.min() >= 0

    warm_plain, _ = predict_warm(Zc, Zd, R, mask, sigmas=(0.3, 0.3))
    warm_ones, _ = predict_warm(Zc, Zd, R, mask, sigmas=(0.3, 0.3),
                                drug_prior=np.ones((m, m)))
    warm_gated, _ = predict_warm(Zc, Zd, R, mask, sigmas=(0.3, 0.3),
                                 drug_prior=prior, eps=0.02)
    assert np.allclose(warm_plain, warm_ones)
    assert not np.allclose(warm_plain, warm_gated)

    Rc, means = center_per_drug(R, mask)
    order = np.argsort(warm_gated[0])
    d1, d2 = int(order[0]), int(order[1])
    cert = lipschitz_certificate(
        Zc[0], Zd[d1], Zd[d2], Zc, Zd, Rc, mask, 0.3, 0.3,
        float(means[d1]), float(means[d2]), lower_is_better=True, pgd=False,
        gate1=gate[d1], gate2=gate[d2])
    assert np.isclose(cert.margin, warm_gated[0, d2] - warm_gated[0, d1])


def test_loo_sensitivity_identity(small_task):
    """True LOO change equals alpha*(R-Rhat)/(1-alpha)."""
    task = small_task
    Zc, Zd, R, mask = task["Zc"], task["Zd"], task["R"], task["mask"]
    j, i = 2, 5
    other = np.arange(Zd.shape[0]) != j
    Rc, means = center_per_drug(R[:, other], mask[:, other])
    sigma_c, sigma_d = 0.3, 0.3
    K, alpha, Z = representer_weights(i, Zd[j], Zc, Zd[other],
                                      mask[:, other], sigma_c, sigma_d)
    S = (K * Rc).sum()
    Rhat = S / Z
    # remove a training pair (i, k)
    train_cols = np.flatnonzero(other)
    k = 0
    while not bool(mask[i, train_cols[k]]):
        k += 1
    K_minus = K.copy()
    K_minus[i, k] = 0
    Rhat_loo = (K_minus * Rc).sum() / K_minus.sum()
    delta_true = Rhat - Rhat_loo
    delta_pred = loo_sensitivity(alpha[i, k], Rc[i, k], Rhat)
    assert np.isclose(delta_true, delta_pred, atol=1e-8)


def test_affine_raw_coefficients_and_evidence_certificate():
    alpha = np.array([[0.2, 0.1], [0.3, 0.4]])
    mask = np.ones_like(alpha)
    beta = np.array([0.25, 0.75])
    gamma = affine_raw_response_coefficients(alpha, mask, beta)
    assert np.isclose(gamma.sum(), 1.0)
    R = np.array([[1.0, 2.0], [3.0, 5.0]])
    means = R.mean(axis=0)
    Rc = R - means
    assert np.isclose((gamma * R).sum(),
                      (alpha * Rc).sum() + beta @ means)
    other = gamma.copy()
    other[0, 0] += 0.2
    radius = evidence_perturbation_radius(0.4, gamma, other)
    assert np.isclose(radius, 2.0)


def test_gradient_matches_finite_difference(small_task):
    task = small_task
    Zc, Zd, R, mask = task["Zc"], task["Zd"], task["R"], task["mask"]
    j = 2
    other = np.arange(Zd.shape[0]) != j
    Rc, means = center_per_drug(R[:, other], mask[:, other])
    z = Zc[0].copy()
    rng = np.random.default_rng(3)
    v = rng.normal(size=z.shape)
    v /= np.linalg.norm(v)
    eps = 1e-6
    mu = float(means.mean())
    r_plus, _ = nw_predict_query(z + eps * v, Zd[j], Zc, Zd[other], Rc,
                                 mask[:, other], 0.3, 0.3, mu)
    r_minus, _ = nw_predict_query(z - eps * v, Zd[j], Zc, Zd[other], Rc,
                                  mask[:, other], 0.3, 0.3, mu)
    _, g = nw_predict_query(z, Zd[j], Zc, Zd[other], Rc, mask[:, other],
                            0.3, 0.3, mu)
    fd = (r_plus - r_minus) / (2 * eps)
    assert np.isclose(g @ v, fd, atol=1e-5)


def test_lipschitz_certificate_valid(small_task):
    """PGD should never find a flip inside the certified radius."""
    task = small_task
    Zc, Zd, R, mask = task["Zc"], task["Zd"], task["R"], task["mask"]
    Rc_all, means_all = center_per_drug(R, mask)
    zd1, zd2 = Zd[0], Zd[1]
    cert = lipschitz_certificate(Zc[0], zd1, zd2, Zc, Zd, Rc_all, mask,
                                 0.3, 0.3, float(means_all[0]),
                                 float(means_all[1]),
                                 max_radius=1.0, pgd=True)
    if cert.margin > 0 and cert.flipped_by_pgd:
        assert cert.pgd_radius >= cert.certified_radius - 1e-9


def test_lipschitz_lower_is_better_margin(small_task):
    task = small_task
    Zc, Zd, R, mask = task["Zc"], task["Zd"], task["R"], task["mask"]
    Rc, means = center_per_drug(R, mask)
    warm, sigmas = predict_warm(Zc, Zd, R, mask, sigmas=(0.3, 0.3))
    order = np.argsort(warm[0])
    d1, d2 = int(order[0]), int(order[1])
    cert = lipschitz_certificate(
        Zc[0], Zd[d1], Zd[d2], Zc, Zd, Rc, mask, *sigmas,
        float(means[d1]), float(means[d2]), lower_is_better=True, pgd=False)
    assert cert.margin > 0
    assert np.isclose(cert.margin, warm[0, d2] - warm[0, d1])


def test_conformal_coverage(small_task):
    task = small_task
    Zc, Zd, R, mask = task["Zc"], task["Zd"], task["R"], task["mask"]
    preds, _ = predict_lodo(Zc, Zd, R, mask)
    m = Zd.shape[0]
    calib = np.arange(0, m // 2)
    test = np.arange(m // 2, m)
    out = evaluate_conformal(R, mask, preds, calib, test, alpha=0.2)
    assert 0.5 <= out["coverage"] <= 1.0
    grouped = evaluate_group_conformal(R, mask, preds, calib, test, alpha=0.2)
    assert 0.0 <= grouped["group_coverage"] <= 1.0
    assert grouped["n_calib_drugs"] == len(calib)
    assert grouped["mean_width"] >= out["mean_width"]
    quantile_grouped = evaluate_quantile_group_conformal(
        R, mask, preds, calib, test, alpha=0.2, within_level=0.8)
    assert 0.0 <= quantile_grouped["profile_coverage"] <= 1.0
    assert quantile_grouped["mean_width"] <= grouped["mean_width"]


def test_cold_start_eauc_is_zero_for_perfect_predictions(small_task):
    task = small_task
    score = cold_start_eauc(task["R"], task["mask"], task["R"])
    assert np.isclose(score["cs_eauc"], 0.0)
    assert len(score["eccentricity_quartile_mae"]) == 4


# ---------------------------------------------------------------------------
# Numerical counterparts of the machine-checked theorems in ../formal/.
# Each test names the Lean theorem it mirrors, so a change to one side of the
# pair shows up as a failure on the other.
# ---------------------------------------------------------------------------
def test_pathway_prior_is_psd_and_hadamard_closed():
    """Mirrors KPRS.psd_pathwayPrior and KPRS.psd_drugKernel."""
    rng = np.random.default_rng(3)
    labels = np.array(["a", "b", "a", "c", "b", "c", "a"])
    P = pathway_prior_matrix(labels)
    ones = np.ones_like(P)
    for eps in (0.0, 0.02, 0.5, 1.0):
        # the implementation writes P + eps (1 - P); the paper writes
        # eps J + (1 - eps) P.  They are the same matrix, and only the second
        # admits a valid PSD proof.
        H = P + eps * (1.0 - P)
        assert np.allclose(H, eps * ones + (1.0 - eps) * P)
        assert np.allclose(H, H.T)
        assert np.linalg.eigvalsh(H).min() > -1e-10
        same = labels[:, None] == labels[None, :]
        assert np.allclose(H[same], 1.0)
        if (~same).any():
            assert np.allclose(H[~same], eps)
        Zd = normalize_rows(rng.normal(size=(len(labels), 6)))
        Kd = rbf_cosine_kernel(Zd, Zd, 0.4) * H
        assert np.linalg.eigvalsh(Kd).min() > -1e-10


def test_ones_minus_pathway_is_not_psd():
    """Mirrors KPRS.not_psd_onesMinusPathway: the discarded decomposition."""
    P = np.eye(2)
    bad = np.ones((2, 2)) - P
    x = np.array([1.0, -1.0])
    assert x @ bad @ x < 0
    assert np.linalg.eigvalsh(bad).min() < 0


def test_gaussian_gradient_constant_is_two_sigma_squared():
    """Mirrors KPRS.deriv_gaussian_slice: the factor is 1/(2 sigma^2)."""
    sigma, t, h = 0.37, 0.83, 1e-6

    def f(x):
        return np.exp(-(x ** 2) / (4 * sigma ** 2))

    numerical = (f(t + h) - f(t - h)) / (2 * h)
    assert np.isclose(numerical, -(t / (2 * sigma ** 2)) * f(t), rtol=1e-6)
    assert not np.isclose(numerical, -(t / (sigma ** 2)) * f(t), rtol=1e-3)


def test_cold_start_minimax_lower_bound():
    """Mirrors KPRS.cold_start_minimax: no predictor is right about both."""
    rng = np.random.default_rng(5)
    support = rng.normal(size=(12, 3))
    for L in (0.5, 2.0):
        for _ in range(20):
            z = rng.normal(size=3) * 2.5
            dist = float(np.min(np.linalg.norm(support - z, axis=1)))
            f_plus, f_minus = L * dist, -L * dist
            for pred in rng.normal(size=5) * 3:
                worst = max(abs(pred - f_plus), abs(pred - f_minus))
                assert worst >= L * dist - 1e-9


def test_ranking_certificate_is_tight():
    """Mirrors KPRS.ranking_certificate_tight: equality already permits a tie."""
    L, r = 1.3, 0.7

    def f1(y):
        return L * (r - y)

    def f2(y):
        return L * (y - r)

    for y in np.linspace(-r, r, 21):
        assert abs(f1(y) - f1(0.0)) <= L * r + 1e-12
        assert abs(f2(y) - f2(0.0)) <= L * r + 1e-12
    assert np.isclose(f1(0.0) - f2(0.0), r * (L + L))
    assert not (f2(r) < f1(r))          # the strict preference is already lost


def test_conformal_level_is_attained():
    """Mirrors KPRS.card_le_order_statistic and KPRS.conformal_level."""
    rng = np.random.default_rng(11)
    for n in (17, 40, 113):
        scores = rng.gamma(2.0, 1.0, size=n)
        for alpha in (0.05, 0.1, 0.2):
            k = int(np.ceil((1 - alpha) * (n + 1)))
            if k > n:
                continue
            q = np.sort(scores)[k - 1]
            assert int((scores <= q).sum()) >= k
            assert (k / n) >= (1 - alpha) - 1e-12
