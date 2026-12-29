"""XAI + conformal + counterfactual experiments on GDSCv2.

Every audit output in this file is computed on the *headline* estimator: the
same frozen features, the same label-free global bandwidths, and the same
pathway-gated drug kernel that produce the reported LODO accuracy.  Passing
``--pathway-eps`` without a readable pathway file falls back to the
chemistry-only kernel and says so, because a silent fallback would make the
conformal and certificate numbers describe a different estimator from the one
the paper reports.

Usage:
    python scripts/run_xai_conformal.py \
        --data data/processed/gdsc2_full.npz \
        --cell-embeddings embeddings/cell_scgpt_full_avg.npy \
        --drug-embeddings embeddings/drug_ecfp4_chemberta_cat.npy \
        --out results/xai_conformal_full.json
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from kprs.nw import (center_per_drug, evaluate_lodo, predict_lodo,  # noqa: E402
                     predict_warm)
from kprs.kernels import median_bandwidth, rbf_cosine_kernel  # noqa: E402
from kprs.xai import (affine_raw_response_coefficients,  # noqa: E402
                      evidence_perturbation_radius, lipschitz_certificate,
                      nw_predict_query, representer_weights)
from kprs.conformal import (evaluate_conformal,  # noqa: E402
                            evaluate_group_conformal,
                            evaluate_quantile_group_conformal)
from kprs.metrics import spearman  # noqa: E402


def pathway_indicator(drug_ids: np.ndarray, pathway_file: Path) -> np.ndarray | None:
    """Literal shared-TARGET_PATHWAY indicator, as used by the headline run.

    Read with the standard-library csv reader rather than pandas: this script is
    part of the release audit, and the two columns it needs do not justify a
    heavyweight dependency.
    """
    if not pathway_file.exists():
        return None
    import csv
    mapping: dict[int, str] = {}
    with pathway_file.open(newline="") as handle:
        for row in csv.DictReader(handle):
            try:
                drug_id = int(float(row["DRUG_ID"]))
            except (TypeError, ValueError):
                continue
            # Match the pandas path used elsewhere: only a genuinely empty
            # field becomes "Unknown", and values are not otherwise rewritten.
            mapping[drug_id] = row.get("TARGET_PATHWAY") or "Unknown"
    labels = np.asarray([mapping.get(int(x), "Unknown") for x in drug_ids],
                        dtype=object)
    return np.equal.outer(labels, labels).astype(np.float64)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--cell-embeddings", required=True)
    ap.add_argument("--drug-embeddings", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--pathway-file",
                    default="data/raw/gdsc/screened_compounds_rel_8.5.csv")
    ap.add_argument("--pathway-eps", type=float, default=0.02)
    ap.add_argument("--n-xai", type=int, default=200)
    ap.add_argument("--n-cert", type=int, default=100)
    args = ap.parse_args()

    d = np.load(args.data, allow_pickle=True)
    R, mask = d["R"], d["mask"]
    Zc = np.load(args.cell_embeddings)
    Zd = np.load(args.drug_embeddings)
    n, m = R.shape

    prior = pathway_indicator(d["drug_ids"], Path(args.pathway_file))
    eps = args.pathway_eps
    if prior is None:
        print("WARNING: no pathway file; auditing the chemistry-only kernel")
        gate = np.ones((m, m), dtype=np.float64)
    else:
        gate = prior + eps * (1.0 - prior)
        print(f"pathway gate: eps={eps:g}, "
              f"{int(prior.sum())} same-pathway drug pairs")

    # Label-free global bandwidths, identical to the headline protocol.
    sigma_c, sigma_d = median_bandwidth(Zc), median_bandwidth(Zd)
    preds, sigmas = predict_lodo(Zc, Zd, R, mask, sigmas=(sigma_c, sigma_d),
                                 drug_prior=prior, eps=eps)
    audited = evaluate_lodo(R, mask, preds)
    print(f"audited estimator: mean per-drug PCC {audited.mean_pcc:.6f}")
    Rc_all, means_all = center_per_drug(R, mask)

    rng = np.random.default_rng(0)

    # ---- 1. Conformal prediction (50/50 drug split), three granularities ----
    perm = rng.permutation(m)
    calib, test = perm[: m // 2], perm[m // 2:]
    conf = evaluate_conformal(R, mask, preds, calib, test, alpha=0.1)
    group_conf = evaluate_group_conformal(R, mask, preds, calib, test,
                                          alpha=0.1)
    profile_conf = evaluate_quantile_group_conformal(
        R, mask, preds, calib, test, alpha=0.1, within_level=0.9)
    for name, record in (("pairwise", conf), ("group", group_conf),
                         ("profile 90%", profile_conf)):
        print(f"{name} conformal:",
              {k: round(v, 4) if isinstance(v, float) else v
               for k, v in record.items()})

    # ---- 2. Representer LOO faithfulness on random query pairs ----
    true_deltas, pred_deltas = [], []
    n_xai = min(args.n_xai, int(mask.sum()))
    obs_pairs = np.argwhere(mask.astype(bool))
    chosen = obs_pairs[rng.choice(len(obs_pairs), size=n_xai, replace=False)]
    for (i, j) in chosen:
        other = np.flatnonzero(np.arange(m) != j)
        Rc, means = center_per_drug(R[:, other], mask[:, other])
        K, alpha, Z = representer_weights(i, Zd[j], Zc, Zd[other],
                                          mask[:, other], sigma_c, sigma_d,
                                          drug_gate=gate[j][other])
        S = (K * Rc).sum()
        Rhat = S / Z
        # pick the top-weight observed pair
        flat = np.argmax(K * mask[:, other])
        i2, k2 = np.unravel_index(flat, K.shape)
        K_minus = K.copy()
        K_minus[i2, k2] = 0
        Rhat_loo = (K_minus * Rc).sum() / K_minus.sum()
        true_deltas.append(Rhat - Rhat_loo)
        pred_deltas.append(alpha[i2, k2] * (Rc[i2, k2] - Rhat)
                           / max(1e-12, 1.0 - alpha[i2, k2]))
    rho = spearman(np.array(true_deltas), np.array(pred_deltas))
    print(f"LOO faithfulness Spearman ({n_xai} queries): {rho:.4f}")

    # ---- 3. Certificates on the same warm-start rankings ----
    # Two threat models, one estimator, one set of queries: perturbing the cell
    # embedding, and perturbing the recorded response evidence.
    warm_preds, _ = predict_warm(Zc, Zd, R, mask, sigmas=sigmas,
                                 drug_prior=prior, eps=eps)
    Kc_full = rbf_cosine_kernel(Zc, Zc, sigma_c)
    Kd_full = rbf_cosine_kernel(Zd, Zd, sigma_d) * gate
    cert_threshold = 0.01
    robust, fragile, margins, radii = 0, 0, [], []
    evidence_radii, evidence_margins = [], []
    pgd_flips = 0
    n_cert = min(args.n_cert, n)
    cells = rng.choice(n, size=n_cert, replace=False)
    for ci in cells:
        preds_cell = warm_preds[ci]
        order = np.argsort(preds_cell)  # lower log IC50 -> more sensitive
        d1, d2 = int(order[0]), int(order[1])
        cert = lipschitz_certificate(
            Zc[ci], Zd[d1], Zd[d2], Zc, Zd, Rc_all, mask,
            sigma_c, sigma_d, float(means_all[d1]), float(means_all[d2]),
            max_radius=1.0, pgd=True, lower_is_better=True,
            gate1=gate[d1], gate2=gate[d2], seed=0)
        if cert.margin > 0:
            margins.append(cert.margin)
            radii.append(cert.certified_radius)
            pgd_flips += int(cert.flipped_by_pgd)
            if cert.certified_radius >= cert_threshold:
                robust += 1
            else:
                fragile += 1
        gammas = []
        for dj in (d1, d2):
            pair_weight = np.outer(Kc_full[ci], Kd_full[dj]) * mask
            alpha_w = pair_weight / pair_weight.sum()
            beta = np.zeros(m, dtype=np.float64)
            beta[dj] = 1.0
            gammas.append(affine_raw_response_coefficients(alpha_w, mask, beta))
        evidence_margin = float(warm_preds[ci, d2] - warm_preds[ci, d1])
        evidence_margins.append(evidence_margin)
        evidence_radii.append(evidence_perturbation_radius(
            evidence_margin, gammas[0], gammas[1]))
    pct_robust = robust / max(1, robust + fragile)
    print(f"certificate: {robust}/{robust+fragile} have radius >= "
          f"{cert_threshold:g} ({pct_robust:.2%}); median radius "
          f"{np.median(radii):.6f}; PGD flips {pgd_flips}")
    evidence_radii = np.asarray(evidence_radii, dtype=np.float64)
    print(f"evidence-noise certificate: median radius "
          f"{np.median(evidence_radii):.4f} log-IC50; "
          f"{np.mean(evidence_radii >= 0.10):.0%} above 0.10")

    out = {"estimator": {"pathway_gate": prior is not None,
                         "pathway_eps": eps,
                         "bandwidths": "label-free global median heuristic",
                         "lodo_mean_pcc": float(audited.mean_pcc),
                         "lodo_rmse": float(audited.rmse)},
           "conformal": conf,
           "group_conformal": group_conf,
           "profile_conformal": profile_conf,
           "loo_faithfulness_spearman": rho,
           "loo_pairs": {"explicit_refit": [float(v) for v in true_deltas],
                         "closed_form": [float(v) for v in pred_deltas]},
           "certificate_radii": [float(v) for v in radii],
           "certificate_margins": [float(v) for v in margins],
           "certificate": {"robust": robust, "fragile": fragile,
                           "pct_robust": pct_robust,
                           "radius_threshold": cert_threshold,
                           "mean_margin": float(np.mean(margins)),
                           "median_radius": float(np.median(radii)),
                           "mean_radius": float(np.mean(radii)),
                           "min_radius": float(np.min(radii)),
                           "max_radius": float(np.max(radii)),
                           "median_radius_over_sigma_c": float(
                               np.median(radii) / sigma_c),
                           "pgd_flips": pgd_flips,
                           "n_valid": len(radii)},
           "evidence_noise_certificate": {
               "n": int(len(evidence_radii)),
               "unit": "log-IC50 perturbation per observed response",
               "mean_margin": float(np.mean(evidence_margins)),
               "median_radius": float(np.median(evidence_radii)),
               "q10_radius": float(np.quantile(evidence_radii, 0.1)),
               "q90_radius": float(np.quantile(evidence_radii, 0.9)),
               "fraction_radius_ge_0.05": float(np.mean(evidence_radii >= 0.05)),
               "fraction_radius_ge_0.10": float(np.mean(evidence_radii >= 0.10)),
               "fraction_radius_ge_0.25": float(np.mean(evidence_radii >= 0.25)),
               "radii": [float(v) for v in evidence_radii]},
           "bandwidths": {"sigma_c": float(sigma_c),
                          "sigma_d": float(sigma_d)}}
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(out, indent=2))
    print("saved", args.out)


if __name__ == "__main__":
    main()
