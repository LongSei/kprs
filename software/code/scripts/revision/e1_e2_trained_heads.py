"""E1/E2: trained heads under the submitted grouped protocol (Table 3), given
(E1) the same pathway information K-PRS uses and/or (E2) per-drug residual
targets with the K-PRS label-free drug offset.

Everything else follows scripts/run_grouped_fusion.py: label-free PCA-64 per
branch, outer folds seed 2027, inner validation = 20% of training drugs
(rng 5000+outer), the same 3-config grid, early stopping (patience 4, <=20
epochs), selection by mean per-drug PCC, refit on all outer-training drugs.

Run from software/code/:
    python scripts/revision/e1_e2_trained_heads.py --out results/revision/e1_e2_trained_heads.json
"""
from __future__ import annotations

import argparse
import copy
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from scipy.stats import wilcoxon
from sklearn.decomposition import PCA
from sklearn.linear_model import Ridge

CODE = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(CODE))
from kprs.kernels import median_bandwidth, pathway_prior_matrix, rbf_cosine_kernel  # noqa: E402
from kprs.metrics import bootstrap_ci, pearson  # noqa: E402

UNKNOWN = ("", "unknown", "unclassified", "other")
DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")
CONFIGS = [
    {"hidden": 64, "dropout": 0.0, "lr": 1e-3, "weight_decay": 1e-4, "batch_size": 8192},
    {"hidden": 64, "dropout": 0.1, "lr": 3e-4, "weight_decay": 1e-3, "batch_size": 8192},
    {"hidden": 128, "dropout": 0.1, "lr": 1e-3, "weight_decay": 1e-4, "batch_size": 8192},
]


class Head(nn.Module):
    """Same architecture as CompactFusionHead, with separate branch widths."""

    def __init__(self, dc, dd, hidden, dropout):
        super().__init__()
        self.cell = nn.Linear(dc, hidden)
        self.drug = nn.Linear(dd, hidden)
        self.out = nn.Sequential(nn.ReLU(), nn.Dropout(dropout), nn.Linear(3 * hidden, hidden),
                                 nn.ReLU(), nn.Dropout(dropout), nn.Linear(hidden, 1))

    def forward(self, zc, zd):
        hc, hd = self.cell(zc), self.drug(zd)
        return self.out(torch.cat([hc, hd, hc * hd], dim=-1)).squeeze(-1)


def pairs_of(mask, drugs):
    sel = np.zeros(mask.shape[1], bool)
    sel[np.asarray(drugs, int)] = True
    return np.argwhere(mask.astype(bool) & sel[None, :]).astype(np.int64)


def drug_means(R, mask, drugs):
    mu = np.zeros(R.shape[1])
    for k in drugs:
        s = mask[:, k] > 0
        mu[k] = R[s, k].mean()
    return mu


def per_drug_pcc_pairs(R, pairs, vals):
    out = []
    for k in np.unique(pairs[:, 1]):
        s = pairs[:, 1] == k
        out.append(pearson(R[pairs[s, 0], k], vals[s]))
    return float(np.nanmean(out))


def cell_feature(R, mask, train_drugs, pairs):
    """Leave-own-drug-out cell mean over training drugs (no target leakage)."""
    sel = np.zeros(R.shape[1], bool)
    sel[train_drugs] = True
    M = mask * sel[None, :]
    tot, cnt = (R * M).sum(1), M.sum(1)
    i, k = pairs[:, 0], pairs[:, 1]
    own = M[i, k] > 0
    num = tot[i] - np.where(own, R[i, k], 0.0)
    den = cnt[i] - own
    return np.divide(num, den, out=np.zeros(len(pairs)), where=den > 0)


class Task:
    """Builds inputs/targets for one variant, given training drugs only."""

    def __init__(self, Zc, Zd, R, mask, residual, cell_hist, offset_fn):
        self.Zc, self.Zd, self.R, self.mask = Zc, Zd, R, mask
        self.residual, self.cell_hist, self.offset_fn = residual, cell_hist, offset_fn

    def xy(self, pairs, train_drugs):
        zc = self.Zc[pairs[:, 0]]
        if self.cell_hist:
            cf = cell_feature(self.R, self.mask, train_drugs, pairs)
            zc = np.hstack([zc, ((cf - self._cf_mu) / self._cf_sd)[:, None]])
        zd = self.Zd[pairs[:, 1]]
        return zc.astype(np.float32), zd.astype(np.float32)

    def fit_stats(self, train_drugs):
        p = pairs_of(self.mask, train_drugs)
        if self.cell_hist:
            cf = cell_feature(self.R, self.mask, train_drugs, p)
            self._cf_mu, self._cf_sd = cf.mean(), max(cf.std(), 1e-8)
        y = self.R[p[:, 0], p[:, 1]]
        if self.residual:
            self._mu = drug_means(self.R, self.mask, train_drugs)
            y = y - self._mu[p[:, 1]]
        return p, y

    def back(self, pairs, vals, train_drugs, test_drugs):
        if not self.residual:
            return vals
        off = self.offset_fn(train_drugs, test_drugs)  # dict drug -> offset
        return vals + np.asarray([off[k] for k in pairs[:, 1]])


def fit_head(task, train_drugs, val_drugs, cfg, epochs=20, patience=4, fixed=None, seed=0):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    p, y = task.fit_stats(train_drugs)
    ym, ys = float(y.mean()), max(float(y.std()), 1e-8)
    zc, zd = task.xy(p, train_drugs)
    zc, zd = torch.from_numpy(zc).to(DEV), torch.from_numpy(zd).to(DEV)
    yt = torch.from_numpy(((y - ym) / ys).astype(np.float32)).to(DEV)
    if val_drugs is not None:
        pv = pairs_of(task.mask, val_drugs)
        vzc, vzd = (torch.from_numpy(a).to(DEV) for a in task.xy(pv, train_drugs))
    model = Head(zc.shape[1], zd.shape[1], cfg["hidden"], cfg["dropout"]).to(DEV)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    lossf = nn.MSELoss()
    best, best_ep, stale = -np.inf, 0, 0
    state = copy.deepcopy(model.state_dict())
    for ep in range(1, (fixed or epochs) + 1):
        model.train()
        perm = torch.from_numpy(rng.permutation(len(p))).to(DEV)
        for s in range(0, len(p), cfg["batch_size"]):
            idx = perm[s:s + cfg["batch_size"]]
            loss = lossf(model(zc[idx], zd[idx]), yt[idx])
            opt.zero_grad()
            loss.backward()
            opt.step()
        if val_drugs is None:
            state, best_ep = copy.deepcopy(model.state_dict()), ep
            continue
        model.eval()
        with torch.no_grad():
            v = model(vzc, vzd).cpu().numpy() * ys + ym
        sc = per_drug_pcc_pairs(task.R, pv, v)
        if sc > best + 1e-5:
            best, best_ep, stale = sc, ep, 0
            state = copy.deepcopy(model.state_dict())
        else:
            stale += 1
            if stale >= patience:
                break
    model.load_state_dict(state)
    return model, {"best_val_pcc": None if val_drugs is None else float(best),
                   "best_epoch": int(best_ep), "ym": ym, "ys": ys}


def run_head_variant(task, R, mask, folds, name):
    m = R.shape[1]
    P = np.full(R.shape, np.nan)
    audit = []
    for outer, test in enumerate(folds):
        avail = np.setdiff1d(np.arange(m), test)
        sh = np.random.default_rng(5000 + outer).permutation(avail)
        val, fit = sh[:max(1, len(sh) // 5)], sh[max(1, len(sh) // 5):]
        trials = []
        for cid, cfg in enumerate(CONFIGS):
            _, info = fit_head(task, fit, val, cfg, seed=outer * 100 + cid)
            trials.append({"config_id": cid, **info})
        best = max(trials, key=lambda t: t["best_val_pcc"])
        model, info = fit_head(task, avail, None, CONFIGS[best["config_id"]],
                               fixed=max(1, best["best_epoch"]), seed=9000 + outer)
        pt = pairs_of(mask, test)
        zc, zd = (torch.from_numpy(a).to(DEV) for a in task.xy(pt, avail))
        model.eval()
        with torch.no_grad():
            v = model(zc, zd).cpu().numpy() * info["ys"] + info["ym"]
        P[pt[:, 0], pt[:, 1]] = task.back(pt, v, avail, test)
        audit.append({"outer": outer, "selected": best["config_id"],
                      "refit_epochs": max(1, best["best_epoch"]),
                      "val_pcc": [t["best_val_pcc"] for t in trials]})
        print(f"{name} fold {outer}: cfg {best['config_id']} ep {best['best_epoch']}", flush=True)
    return P, audit


def run_ridge_variant(R, mask, Zc, Zd, folds, residual, offset_fn, alphas=(0.1, 1, 10, 100, 1000)):
    m = R.shape[1]
    P = np.full(R.shape, np.nan)
    audit = []
    X = lambda p: np.hstack([Zc[p[:, 0]], Zd[p[:, 1]]])  # noqa: E731
    for outer, test in enumerate(folds):
        avail = np.setdiff1d(np.arange(m), test)
        sh = np.random.default_rng(5000 + outer).permutation(avail)
        val, fit = sh[:max(1, len(sh) // 5)], sh[max(1, len(sh) // 5):]

        def train(drugs, a):
            p = pairs_of(mask, drugs)
            y = R[p[:, 0], p[:, 1]]
            if residual:
                y = y - drug_means(R, mask, drugs)[p[:, 1]]
            return Ridge(alpha=a).fit(X(p), y)
        pv = pairs_of(mask, val)
        scores = {a: per_drug_pcc_pairs(R, pv, train(fit, a).predict(X(pv))) for a in alphas}
        a = max(scores, key=scores.get)
        pt = pairs_of(mask, test)
        v = train(avail, a).predict(X(pt))
        if residual:
            off = offset_fn(avail, test)
            v = v + np.asarray([off[k] for k in pt[:, 1]])
        P[pt[:, 0], pt[:, 1]] = v
        audit.append({"outer": outer, "alpha": a, "val_pcc": scores})
    return P, audit


def summarize(R, mask, P):
    m = R.shape[1]
    pcc, rmse = np.full(m, np.nan), np.full(m, np.nan)
    for j in range(m):
        s = mask[:, j].astype(bool) & np.isfinite(P[:, j])
        if s.sum() > 1:
            pcc[j] = pearson(R[s, j], P[s, j])
            rmse[j] = np.sqrt(np.mean((P[s, j] - R[s, j]) ** 2))
    ci = bootstrap_ci(pcc[np.isfinite(pcc)], seed=0)
    return {"mean_pcc": float(np.nanmean(pcc)), "median_pcc": float(np.nanmedian(pcc)),
            "ci95": [float(ci[0]), float(ci[1])], "mean_per_drug_rmse": float(np.nanmean(rmse)),
            "per_drug_pcc": pcc.tolist(), "per_drug_rmse": rmse.tolist()}


def paired(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    k = np.isfinite(a) & np.isfinite(b)
    return {"mean_diff": float(np.mean(a[k] - b[k])), "a_wins": int(np.sum(a[k] > b[k])),
            "n": int(k.sum()), "p": float(wilcoxon(a[k], b[k]).pvalue)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--only", default="", help="comma list of variant names")
    args = ap.parse_args()
    t0 = time.time()
    d = np.load(CODE / "data/processed/gdsc2_full.npz", allow_pickle=True)
    R = np.asarray(d["R"], float)
    mask = np.asarray(d["mask"], float)
    R = np.where(mask > 0, R, 0.0)
    Zc_raw = np.load(CODE / "embeddings/cell_scgpt_full_avg.npy")
    Zd_raw = np.load(CODE / "embeddings/drug_ecfp4_chemberta_cat.npy").astype(float)
    t = pd.read_csv(CODE / "data/raw/gdsc/screened_compounds_rel_8.5.csv")
    t["DRUG_ID"] = pd.to_numeric(t["DRUG_ID"], errors="coerce")
    mp = dict(zip(t["DRUG_ID"], t["TARGET_PATHWAY"].fillna("Unknown")))
    labels = np.asarray([mp.get(int(x), "Unknown") for x in d["drug_ids"]], dtype=object)
    known = ~np.isin(np.asarray([str(x).strip().lower() for x in labels]), UNKNOWN)
    m = R.shape[1]

    # Label-free features, as in run_grouped_fusion.py.
    Zc = PCA(n_components=64, random_state=0).fit_transform(Zc_raw)
    Zd = PCA(n_components=64, random_state=0).fit_transform(Zd_raw)
    Zc /= np.maximum(Zc.std(0, keepdims=True), 1e-8)
    Zd /= np.maximum(Zd.std(0, keepdims=True), 1e-8)
    paths = sorted({str(x) for x, k in zip(labels, known) if k})
    onehot = np.zeros((m, len(paths)))
    for j, (x, k) in enumerate(zip(labels, known)):
        if k:
            onehot[j, paths.index(str(x))] = 1.0
    # K-PRS gated drug kernel (Table 3 configuration), label-free.
    cons = pathway_prior_matrix(labels)
    ratios = []
    for j, lab in enumerate(labels):
        if known[j]:
            same = int(np.sum((labels == lab) & known)) - 1
            if same > 0 and (m - 1 - same) > 0:
                ratios.append(same / (m - 1 - same))
    beps = float(np.median(ratios))
    Kd = rbf_cosine_kernel(Zd_raw, Zd_raw, median_bandwidth(Zd_raw)) * (cons + beps * (1 - cons))
    Kd_feat = (Kd - Kd.mean(0)) / np.maximum(Kd.std(0), 1e-8)

    def kprs_offset(train, test):
        mu = drug_means(R, mask, train)
        return {int(k): float(Kd[k, train] @ mu[train] / Kd[k, train].sum()) for k in test}

    rng = np.random.default_rng(2027)
    folds = [np.asarray(x, int) for x in np.array_split(rng.permutation(m), 5)]
    variants = {
        "F0_fusion_reproduce": (Zd, False, False),
        "E1a_fusion_pathway_onehot": (np.hstack([Zd, onehot]), False, False),
        "E1b_fusion_gated_kernel_row": (np.hstack([Zd, Kd_feat]), False, False),
        "E2a_fusion_residual": (Zd, True, False),
        "E2b_fusion_residual_pathway": (np.hstack([Zd, onehot]), True, False),
        "E2c_fusion_residual_pathway_cellhist": (np.hstack([Zd, onehot]), True, True),
    }
    only = [x for x in args.only.split(",") if x]
    out = {"device": str(DEV), "count_balance_eps": beps, "n_pathway_onehot": len(paths),
           "variants": {}}
    preds = {}
    for name, (zd, resid, hist) in variants.items():
        if only and name not in only:
            continue
        task = Task(Zc, zd, R, mask, resid, hist, kprs_offset)
        P, audit = run_head_variant(task, R, mask, folds, name)
        preds[name] = P
        out["variants"][name] = summarize(R, mask, P) | {"audit": audit}
        print(name, round(out["variants"][name]["mean_pcc"], 4), flush=True)
    for name, resid in [("E2d_ridge_raw_tuned", False), ("E2e_ridge_residual_tuned", True)]:
        if only and name not in only:
            continue
        P, audit = run_ridge_variant(R, mask, Zc, Zd, folds, resid, kprs_offset)
        preds[name] = P
        out["variants"][name] = summarize(R, mask, P) | {"audit": audit}
        print(name, round(out["variants"][name]["mean_pcc"], 4), flush=True)

    ra = json.loads((CODE / "results/reviewer_analyses.json").read_text())["grouped_lodo_controls"]
    kp, cm = np.asarray(ra["kprs"]["per_drug_pcc"]), np.asarray(ra["cell_mean"]["per_drug_pcc"])
    out["reference_submitted"] = {"kprs_grouped": ra["kprs"]["mean_pcc"],
                                  "cell_mean_grouped": ra["cell_mean"]["mean_pcc"]}
    out["paired_pcc"] = {name: {"kprs_vs_variant": paired(kp, v["per_drug_pcc"]),
                                "variant_vs_cell_mean": paired(v["per_drug_pcc"], cm)}
                         for name, v in out["variants"].items()}
    out["wall_seconds"] = time.time() - t0
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(out, indent=1))
    np.savez_compressed(Path(args.out).with_suffix(".npz"), **preds)
    for name, v in out["variants"].items():
        print(name, round(v["mean_pcc"], 4), v["ci95"], "rmse", round(v["mean_per_drug_rmse"], 3),
              out["paired_pcc"][name])
    print("saved", args.out)


if __name__ == "__main__":
    main()
