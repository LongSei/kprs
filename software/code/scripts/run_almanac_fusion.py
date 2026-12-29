#!/usr/bin/env python3
"""The interaction fusion head on NCI-ALMANAC, matching the paper's GDSC control.

``run_almanac.py`` showed a ridge head losing to the per-cell-line mean on this
screen. Ridge is the weaker of the paper's two trained controls, so on its own
it invites the reply that a better architecture would have won. This runs the
same interaction fusion head the paper reports on GDSC: separate linear
branches for the cell and the drug, concatenated with their elementwise
product, then an MLP.

The head is given every chance, because a loss is only interesting if it is not
a loss by neglect:

  * strict LODO, so the comparison is the paper's headline protocol;
  * three configurations, chosen per fold on a held-out fifth of the *training*
    drugs by mean per-drug Pearson, never by test performance;
  * early stopping on that same validation split, then a refit on all available
    drugs for the selected epoch count;
  * a batch size scaled down for this screen. ALMANAC yields about 4.5k
    training pairs against GDSC's 276k, so the paper's batch of 8192 would make
    one gradient step per epoch and starve the head. At 256 the head gets a few
    thousand steps, which is the point: it should fail while well trained, or
    not at all.

Writes its rows into ``data/results/almanac.json`` beside the ridge rows.
"""

from __future__ import annotations

import copy
import json
import os
import sys
from pathlib import Path

import numpy as np

# One thread per process, set before torch is imported so OpenMP sees it.
# The folds run as many processes at once, and each would otherwise claim
# intra-op threads for every core on the box, so sixteen shards on sixteen
# cores would contend for about sixteen times the threads the box has. That
# does not merely run slowly: it makes the runtime unpredictable, and an
# on-box timeout sized against the healthy estimate can then fire on a
# healthy job. setdefault, so a caller can still override it deliberately.
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import torch  # noqa: E402
from torch import nn  # noqa: E402

torch.set_num_threads(1)

# parents[3] is the repository root when this file sits in its usual place. A
# shard copied to a rented box sits at /workspace/job, which has no fourth
# parent, so indexing it raised IndexError and every shard died at import. The
# first test of the payload missed it because the directory it ran from was
# deep enough to have one.
_parents = Path(__file__).resolve().parents
ROOT = _parents[3] if len(_parents) > 3 else _parents[-1]
if (ROOT / "software" / "code").is_dir():
    sys.path.insert(0, str(ROOT / "software" / "code"))

# Only numpy and torch are imported at module scope, so a shard runs on a
# rented box with nothing else installed. Everything that needs rdkit (the
# fingerprints) or scipy (the statistics) is imported inside the function that
# needs it, and both of those run on this machine: the box trains, and the
# merge and the scoring happen here.

FEATURES = "almanac_features.npz"   # R, mask, Zc, Zd, prepared by --features
DEV = torch.device("cpu")
CONFIGS = [
    {"hidden": 64, "dropout": 0.0, "lr": 1e-3, "weight_decay": 1e-4, "batch_size": 256},
    {"hidden": 64, "dropout": 0.1, "lr": 3e-4, "weight_decay": 1e-3, "batch_size": 256},
    {"hidden": 128, "dropout": 0.1, "lr": 1e-3, "weight_decay": 1e-4, "batch_size": 256},
]
# A first pass at 150 saw some folds still improving when the ceiling cut them
# off, which would have left the result open to the reply that the head was
# simply under-trained. 400 with patience 25 lets every fold stop on its own.
MAX_EPOCHS = 400
PATIENCE = 25


def pairs_of(mask: np.ndarray, drugs) -> np.ndarray:
    """Observed (cell, drug) index pairs restricted to ``drugs``."""
    sel = np.zeros(mask.shape[1], bool)
    sel[np.asarray(drugs, int)] = True
    return np.argwhere(mask.astype(bool) & sel[None, :]).astype(np.int64)


def drug_means(R: np.ndarray, mask: np.ndarray, drugs) -> np.ndarray:
    """Per-drug mean over observed cells, indexed by drug column."""
    mu = np.zeros(R.shape[1])
    for k in np.asarray(drugs, int):
        s = mask[:, k] > 0
        if s.any():
            mu[k] = float(R[s, k].mean())
    return mu


def per_drug_pcc_on_pairs(R: np.ndarray, pairs: np.ndarray,
                          yhat: np.ndarray) -> float:
    """Mean per-drug Pearson over the drugs appearing in ``pairs``."""
    vals = []
    for k in np.unique(pairs[:, 1]):
        sel = pairs[:, 1] == k
        if sel.sum() < 3:
            continue
        y, p = R[pairs[sel, 0], k], yhat[sel]
        if np.std(y) < 1e-12 or np.std(p) < 1e-12:
            continue
        vals.append(float(np.corrcoef(y, p)[0, 1]))
    return float(np.mean(vals)) if vals else float("nan")


class Head(nn.Module):
    """The paper's architecture: two branches, their product, then an MLP."""

    def __init__(self, dc: int, dd: int, hidden: int, dropout: float):
        super().__init__()
        self.cell = nn.Linear(dc, hidden)
        self.drug = nn.Linear(dd, hidden)
        self.out = nn.Sequential(
            nn.ReLU(), nn.Dropout(dropout), nn.Linear(3 * hidden, hidden),
            nn.ReLU(), nn.Dropout(dropout), nn.Linear(hidden, 1))

    def forward(self, zc: torch.Tensor, zd: torch.Tensor) -> torch.Tensor:
        hc, hd = self.cell(zc), self.drug(zd)
        return self.out(torch.cat([hc, hd, hc * hd], dim=-1)).squeeze(-1)


def _tensors(Zc, Zd, pairs):
    return (torch.from_numpy(Zc[pairs[:, 0]].astype(np.float32)).to(DEV),
            torch.from_numpy(Zd[pairs[:, 1]].astype(np.float32)).to(DEV))


def train_one(Zc, Zd, R, mask, train_drugs, val_drugs, cfg, residual,
              fixed_epochs=None, seed=0):
    """Fit a head; returns (model, y-scaling, best epoch, best val score)."""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)

    p = pairs_of(mask, train_drugs)
    y = R[p[:, 0], p[:, 1]]
    if residual:
        y = y - drug_means(R, mask, train_drugs)[p[:, 1]]
    ym, ys = float(y.mean()), max(float(y.std()), 1e-8)

    zc, zd = _tensors(Zc, Zd, p)
    yt = torch.from_numpy(((y - ym) / ys).astype(np.float32)).to(DEV)

    pv = None
    if val_drugs is not None:
        pv = pairs_of(mask, val_drugs)
        vzc, vzd = _tensors(Zc, Zd, pv)

    model = Head(Zc.shape[1], Zd.shape[1], cfg["hidden"], cfg["dropout"]).to(DEV)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"],
                            weight_decay=cfg["weight_decay"])
    lossf = nn.MSELoss()
    best, best_ep, stale = -np.inf, 0, 0
    state = copy.deepcopy(model.state_dict())

    for ep in range(1, (fixed_epochs or MAX_EPOCHS) + 1):
        model.train()
        perm = torch.from_numpy(rng.permutation(len(p))).to(DEV)
        for s in range(0, len(p), cfg["batch_size"]):
            idx = perm[s:s + cfg["batch_size"]]
            loss = lossf(model(zc[idx], zd[idx]), yt[idx])
            opt.zero_grad()
            loss.backward()
            opt.step()
        if pv is None:
            state, best_ep = copy.deepcopy(model.state_dict()), ep
            continue
        model.eval()
        with torch.no_grad():
            v = model(vzc, vzd).cpu().numpy() * ys + ym
        if residual:
            v = v + drug_means(R, mask, val_drugs)[pv[:, 1]]
        sc = per_drug_pcc_on_pairs(R, pv, v)
        if np.isfinite(sc) and sc > best + 1e-5:
            best, best_ep, stale = sc, ep, 0
            state = copy.deepcopy(model.state_dict())
        else:
            stale += 1
            if stale >= PATIENCE:
                break
    model.load_state_dict(state)
    return model, (ym, ys), best_ep, best


def fusion_lodo(Zc, Zd, R, mask, residual=False, seed=0, folds=None):
    m = R.shape[1]
    preds = np.full(R.shape, np.nan)
    audit = []
    for j in (range(m) if folds is None else folds):
        avail = np.setdiff1d(np.arange(m), [j])
        sh = np.random.default_rng(seed + j).permutation(avail)
        n_val = max(1, len(sh) // 5)
        val, fit = sh[:n_val], sh[n_val:]

        chosen, best_sc, best_ep = None, -np.inf, MAX_EPOCHS
        for ci, cfg in enumerate(CONFIGS):
            _, _, ep, sc = train_one(Zc, Zd, R, mask, fit, val, cfg,
                                     residual, seed=seed + j)
            if np.isfinite(sc) and sc > best_sc:
                chosen, best_sc, best_ep = ci, sc, max(ep, 1)
        if chosen is None:
            continue

        model, (ym, ys), _, _ = train_one(
            Zc, Zd, R, mask, avail, None, CONFIGS[chosen], residual,
            fixed_epochs=best_ep, seed=seed + j)

        pt = pairs_of(mask, np.array([j]))
        if len(pt) < 3:
            continue
        model.eval()
        with torch.no_grad():
            tzc, tzd = _tensors(Zc, Zd, pt)
            v = model(tzc, tzd).cpu().numpy() * ys + ym
        # Per-drug Pearson is invariant to an additive per-drug offset, so the
        # cold-start offset stays at zero, as in the ridge run.
        preds[pt[:, 0], j] = v
        audit.append({"drug": int(j), "config": chosen,
                      "epochs": int(best_ep), "val_pcc": round(float(best_sc), 5)})
        print(f"    fold {j} done: config {chosen}, {best_ep} epochs, "
              f"val {best_sc:.4f}", flush=True)
    return preds, audit


def build_features(out: Path) -> None:
    """Row-normalised cell and drug features, written once on this machine.

    Fingerprinting is the only step that needs rdkit, so doing it here means a
    rented box installs nothing but torch. Drugs whose structure the parser
    rejects are dropped here, exactly as the ridge run dropped them, so both
    runs score the same 81 columns.
    """
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from run_almanac import ecfp4

    d = np.load(ROOT / "work" / "almanac" / "almanac_aligned.npz",
                allow_pickle=True)
    R, mask, Zc = d["R"], d["mask"], d["Zc"]
    R = np.where(mask > 0, np.nan_to_num(R), 0.0)
    Zd = ecfp4([str(s) for s in d["smiles"]])
    keep = Zd.sum(axis=1) > 0
    R, mask, Zd = R[:, keep], mask[:, keep], Zd[keep]
    Zc = Zc / np.maximum(np.linalg.norm(Zc, axis=1, keepdims=True), 1e-12)
    Zd = Zd / np.maximum(np.linalg.norm(Zd, axis=1, keepdims=True), 1e-12)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out, R=R, mask=mask, Zc=Zc, Zd=Zd,
                        dropped=np.array(int((~keep).sum())))
    print(f"  wrote {out}: {R.shape[0]} cells x {R.shape[1]} drugs, "
          f"{int((~keep).sum())} drugs dropped")


def _load():
    """The prepared features. Numpy only, so a shard needs nothing else."""
    for cand in (Path(FEATURES),
                 ROOT / "work" / "almanac" / FEATURES):
        if cand.exists():
            d = np.load(cand)
            return d["R"], d["mask"], d["Zc"], d["Zd"]
    raise SystemExit(f"  missing {FEATURES}; run with --features first")


def run_shard(index: int, total: int, out_dir: Path) -> None:
    """One slice of the folds, as its own process.

    Folds are independent, so they shard cleanly. They run as separate
    processes rather than through a pool because torch and a forked worker
    deadlock on Linux, and a shard that writes its own file also means a
    crashed shard costs one slice instead of the whole run.
    """
    R, mask, Zc, Zd = _load()
    folds = [j for j in range(R.shape[1]) if j % total == index]
    print(f"  shard {index}/{total}: {len(folds)} folds, "
          f"torch threads {torch.get_num_threads()}, "
          f"OMP_NUM_THREADS {os.environ.get('OMP_NUM_THREADS')}", flush=True)
    preds, audit = fusion_lodo(Zc, Zd, R, mask, residual=False, folds=folds)
    cols = {str(j): [None if not np.isfinite(v) else float(v)
                     for v in preds[:, j]] for j in folds}
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / f"shard_{index:02d}.json").write_text(
        json.dumps({"folds": folds, "cols": cols, "audit": audit}))
    print(f"  shard {index} wrote {len(folds)} columns", flush=True)


def merge(shard_dir: Path, out: Path | None = None) -> None:
    """Assemble the shards into one prediction matrix and score it.

    Refuses to score a partial set. A mean per-drug correlation over whatever
    shards happen to have landed would look like a result and be a different
    quantity, so a missing fold is an error, not a smaller sample.

    ``out`` exists because a test of this function once overwrote the real
    results file with random predictions. A test passes its own path.
    """
    from kprs.metrics import (bootstrap_ci, paired_wilcoxon,  # noqa: PLC0415
                              per_drug_metrics)

    R, mask, Zc, Zd = _load()
    n_cells, m = R.shape
    preds = np.full(R.shape, np.nan)
    audit, count, bad = [], {}, []

    files = sorted(shard_dir.glob("shard_*.json"))
    for f in files:
        part = json.loads(f.read_text())
        for j, col in part["cols"].items():
            j = int(j)
            count[j] = count.get(j, 0) + 1
            if len(col) != n_cells:
                bad.append(f"fold {j}: {len(col)} values, expected {n_cells}")
                continue
            vals = np.array([np.nan if v is None else v for v in col],
                            dtype=float)
            obs = mask[:, j] > 0
            # Only the held-out cells must carry a prediction. The rest are
            # legitimately absent, so finiteness is checked where it is owed
            # and nowhere else.
            n_bad = int((~np.isfinite(vals[obs])).sum())
            if n_bad:
                bad.append(f"fold {j}: {n_bad} of {int(obs.sum())} held-out "
                           f"predictions are not finite")
                continue
            preds[:, j] = vals
        audit.extend(part["audit"])

    need = {j for j in range(m) if (mask[:, j] > 0).sum() >= 3}
    missing = sorted(need - set(count))
    dup = sorted(j for j, c in count.items() if c > 1)
    extra = sorted(set(count) - need)
    problems = []
    if missing:
        problems.append(f"{len(missing)} folds absent {missing[:10]}")
    if dup:
        problems.append(f"{len(dup)} folds written twice {dup[:10]}")
    if extra:
        problems.append(f"{len(extra)} folds not expected {extra[:10]}")
    problems += bad
    if problems:
        # Refuses the whole set, not the offending fold. Dropping a bad fold
        # would silently change the quantity being reported from a mean over
        # every drug to a mean over the drugs that happened to work, which
        # looks like the same number and is not.
        raise SystemExit("  INCOMPLETE, refusing to score:\n    " +
                         "\n    ".join(problems))
    print(f"  merged {len(count)} folds from {len(files)} shards, "
          f"every held-out prediction finite")

    path = out or (ROOT / "data" / "results" / "almanac.json")
    results = json.loads(path.read_text())
    base = np.array(results["cell_mean"]["per_drug_pcc"])
    pcc = per_drug_metrics(R, mask, preds, "pearson")
    ok = np.isfinite(pcc)
    lo, hi = bootstrap_ci(pcc[ok])
    both = ok & np.isfinite(base)
    w = paired_wilcoxon(pcc[both], base[both])
    # Raw target only. The ridge run settled the residualisation question on
    # this screen: centring each training drug moved correlation by 0.0001,
    # so a residual fusion variant would spend compute to confirm a null that
    # is already measured. Reported as what it is: the fusion head was run on
    # the raw target, the ridge head on both.
    results["fusion_raw"] = {
        "name": "fusion head", "mean_pcc": float(np.nanmean(pcc)),
        "ci": [float(lo), float(hi)],
        "mean_rmse": float(np.nanmean(per_drug_metrics(R, mask, preds, "rmse"))),
        "n_drugs": int(ok.sum()), "per_drug_pcc": pcc.tolist(),
        "config_audit": sorted(audit, key=lambda a: a["drug"]),
        "vs_cell_mean": {"wins": int((pcc[both] > base[both]).sum()),
                         "n": int(both.sum()),
                         "delta": float(np.mean(pcc[both] - base[both])), **w},
    }
    path.write_text(json.dumps(results, indent=1))
    print(f"  fusion head  PCC {np.nanmean(pcc):.4f} [{lo:.4f}, {hi:.4f}]  "
          f"beats the cell mean on {int((pcc[both] > base[both]).sum())}/"
          f"{int(both.sum())}, p = {w.get('p', float('nan')):.3g}")
    print(f"  updated {path}")


def main() -> None:
    args = sys.argv[1:]
    shard_dir = ROOT / "work" / "almanac" / "fusion_shards"
    if args and args[0] == "--features":
        build_features(Path(args[1]) if len(args) > 1
                       else ROOT / "work" / "almanac" / FEATURES)
        return
    if args and args[0] == "--merge":
        merge(Path(args[1]) if len(args) > 1 else shard_dir)
        return
    if args and args[0] == "--shard":
        i, n = (int(x) for x in args[1].split("/"))
        run_shard(i, n, Path(args[2]) if len(args) > 2 else shard_dir)
        return
    run_shard(0, 1, shard_dir)
    merge(shard_dir)


if __name__ == "__main__":
    main()
