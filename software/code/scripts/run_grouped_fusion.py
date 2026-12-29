"""Nested, drug-group-held-out tuning of an interaction-aware fusion head.

The original diagnostic script accidentally iterated over the number of drugs
when constructing cell indices.  This corrected control uses every observed
training pair, label-free PCA compression, an explicit multiplicative
interaction, inner-drug validation, early stopping, and five untouched outer
drug folds shared with ``run_reviewer_analyses.py``.
"""

from __future__ import annotations

import argparse
import copy
import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from sklearn.decomposition import PCA

ROOT = Path(__file__).resolve().parents[2]
CODE = ROOT / "code"
sys.path.insert(0, str(CODE))

from kprs.metrics import bootstrap_ci, pearson  # noqa: E402


class CompactFusionHead(nn.Module):
    def __init__(self, d: int, hidden: int, dropout: float):
        super().__init__()
        self.cell = nn.Linear(d, hidden)
        self.drug = nn.Linear(d, hidden)
        self.out = nn.Sequential(
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(3 * hidden, hidden),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, 1),
        )

    def forward(self, zc: torch.Tensor, zd: torch.Tensor) -> torch.Tensor:
        hc, hd = self.cell(zc), self.drug(zd)
        return self.out(torch.cat([hc, hd, hc * hd], dim=-1)).squeeze(-1)


def observed_pairs(mask: np.ndarray, drugs: np.ndarray) -> np.ndarray:
    selected = np.zeros(mask.shape[1], dtype=bool)
    selected[np.asarray(drugs, dtype=int)] = True
    pairs = np.argwhere(mask.astype(bool) & selected[None, :])
    return pairs.astype(np.int64)


def predict_pairs(model: nn.Module, Zc: torch.Tensor, Zd: torch.Tensor,
                  pairs: np.ndarray, y_mean: float, y_std: float,
                  batch_size: int = 16384) -> np.ndarray:
    model.eval()
    out = np.empty(len(pairs), dtype=np.float64)
    with torch.no_grad():
        for start in range(0, len(pairs), batch_size):
            p = pairs[start:start + batch_size]
            values = model(Zc[p[:, 0]], Zd[p[:, 1]]).cpu().numpy()
            out[start:start + len(p)] = values * y_std + y_mean
    return out


def per_drug_pcc(R: np.ndarray, pairs: np.ndarray,
                 values: np.ndarray) -> float:
    scores = []
    for drug in np.unique(pairs[:, 1]):
        sel = pairs[:, 1] == drug
        scores.append(pearson(R[pairs[sel, 0], drug], values[sel]))
    return float(np.nanmean(scores))


def fit_model(Zc: torch.Tensor, Zd: torch.Tensor, R: np.ndarray,
              mask: np.ndarray, train_drugs: np.ndarray,
              validation_drugs: np.ndarray | None, config: dict,
              max_epochs: int = 20, patience: int = 4,
              fixed_epochs: int | None = None, seed: int = 0
              ) -> tuple[nn.Module, dict]:
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    train_pairs = observed_pairs(mask, train_drugs)
    y_train = R[train_pairs[:, 0], train_pairs[:, 1]].astype(np.float32)
    y_mean, y_std = float(y_train.mean()), float(y_train.std())
    y_std = max(y_std, 1e-8)
    y_tensor = torch.from_numpy((y_train - y_mean) / y_std)
    validation_pairs = (observed_pairs(mask, validation_drugs)
                        if validation_drugs is not None else None)

    model = CompactFusionHead(Zc.shape[1], config["hidden"],
                              config["dropout"])
    optimizer = torch.optim.AdamW(model.parameters(), lr=config["lr"],
                                  weight_decay=config["weight_decay"])
    loss_fn = nn.MSELoss()
    best_score, best_epoch, stale = -np.inf, 0, 0
    best_state = copy.deepcopy(model.state_dict())
    epochs = fixed_epochs if fixed_epochs is not None else max_epochs
    batch_size = config.get("batch_size", 8192)
    history = []

    for epoch in range(1, epochs + 1):
        model.train()
        permutation = rng.permutation(len(train_pairs))
        epoch_loss = 0.0
        for start in range(0, len(permutation), batch_size):
            idx = permutation[start:start + batch_size]
            p = train_pairs[idx]
            output = model(Zc[p[:, 0]], Zd[p[:, 1]])
            loss = loss_fn(output, y_tensor[idx])
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            epoch_loss += float(loss.item()) * len(idx)
        row = {"epoch": epoch, "train_mse_scaled": epoch_loss / len(train_pairs)}
        if validation_pairs is not None:
            values = predict_pairs(model, Zc, Zd, validation_pairs,
                                   y_mean, y_std)
            score = per_drug_pcc(R, validation_pairs, values)
            row["validation_mean_pcc"] = score
            if score > best_score + 1e-5:
                best_score, best_epoch, stale = score, epoch, 0
                best_state = copy.deepcopy(model.state_dict())
            else:
                stale += 1
            if stale >= patience:
                history.append(row)
                break
        else:
            best_state = copy.deepcopy(model.state_dict())
            best_epoch = epoch
        history.append(row)

    model.load_state_dict(best_state)
    return model, {
        "best_validation_pcc": (float(best_score)
                                if validation_pairs is not None else None),
        "best_epoch": int(best_epoch),
        "y_mean": y_mean,
        "y_std": y_std,
        "history": history,
    }


def summarize(R: np.ndarray, mask: np.ndarray, preds: np.ndarray) -> dict:
    pcc, squared = [], []
    for j in range(R.shape[1]):
        sel = mask[:, j].astype(bool) & np.isfinite(preds[:, j])
        pcc.append(pearson(R[sel, j], preds[sel, j]))
        squared.append(np.square(R[sel, j] - preds[sel, j]))
    pcc = np.asarray(pcc)
    ci = bootstrap_ci(pcc, seed=0)
    return {
        "mean_pcc": float(np.nanmean(pcc)),
        "median_pcc": float(np.nanmedian(pcc)),
        "ci95": list(ci),
        "rmse": float(np.sqrt(np.mean(np.concatenate(squared)))),
        "per_drug_pcc": pcc.tolist(),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default="results/grouped_fusion.json")
    parser.add_argument("--max-epochs", type=int, default=20)
    args = parser.parse_args()

    dataset = np.load(CODE / "data/processed/gdsc2_full.npz", allow_pickle=True)
    R, mask = dataset["R"], dataset["mask"]
    Zc_raw = np.load(CODE / "embeddings/cell_scgpt_full_avg.npy")
    Zd_raw = np.load(CODE / "embeddings/drug_ecfp4_chemberta_cat.npy")

    # Unlabeled query features are available in inductive LDO.  PCA therefore
    # uses all feature rows but never reads a response value.
    d = 64
    Zc_np = PCA(n_components=d, random_state=0).fit_transform(Zc_raw)
    Zd_np = PCA(n_components=d, random_state=0).fit_transform(Zd_raw)
    Zc_np /= np.maximum(Zc_np.std(axis=0, keepdims=True), 1e-8)
    Zd_np /= np.maximum(Zd_np.std(axis=0, keepdims=True), 1e-8)
    Zc = torch.from_numpy(Zc_np.astype(np.float32))
    Zd = torch.from_numpy(Zd_np.astype(np.float32))

    configs = [
        {"hidden": 64, "dropout": 0.0, "lr": 1e-3,
         "weight_decay": 1e-4, "batch_size": 8192},
        {"hidden": 64, "dropout": 0.1, "lr": 3e-4,
         "weight_decay": 1e-3, "batch_size": 8192},
        {"hidden": 128, "dropout": 0.1, "lr": 1e-3,
         "weight_decay": 1e-4, "batch_size": 8192},
    ]

    rng = np.random.default_rng(2027)
    folds = [np.asarray(x, dtype=int)
             for x in np.array_split(rng.permutation(R.shape[1]), 5)]
    predictions = np.full_like(R, np.nan, dtype=np.float64)
    audit = []
    all_drugs = np.arange(R.shape[1])
    for outer, test in enumerate(folds):
        available = np.setdiff1d(all_drugs, test)
        split_rng = np.random.default_rng(5000 + outer)
        shuffled = split_rng.permutation(available)
        validation = shuffled[: max(1, len(shuffled) // 5)]
        fit = shuffled[len(validation):]
        trials = []
        for config_id, config in enumerate(configs):
            _, info = fit_model(
                Zc, Zd, R, mask, fit, validation, config,
                max_epochs=args.max_epochs, patience=4,
                seed=outer * 100 + config_id)
            trials.append({"config_id": config_id, "config": config,
                           "best_validation_pcc": info["best_validation_pcc"],
                           "best_epoch": info["best_epoch"]})
        selected = max(trials, key=lambda row: row["best_validation_pcc"])
        final_epochs = max(1, selected["best_epoch"])
        model, final_info = fit_model(
            Zc, Zd, R, mask, available, None,
            selected["config"], fixed_epochs=final_epochs,
            seed=9000 + outer)
        pairs = observed_pairs(mask, test)
        values = predict_pairs(model, Zc, Zd, pairs,
                               final_info["y_mean"], final_info["y_std"])
        predictions[pairs[:, 0], pairs[:, 1]] = values
        test_pcc = per_drug_pcc(R, pairs, values)
        audit.append({"outer_fold": outer, "n_fit_drugs": int(len(fit)),
                      "n_validation_drugs": int(len(validation)),
                      "n_test_drugs": int(len(test)), "trials": trials,
                      "selected_config_id": selected["config_id"],
                      "refit_epochs": final_epochs,
                      "outer_test_mean_pcc": test_pcc})
        print(f"fold {outer}: selected {selected['config_id']} at epoch "
              f"{final_epochs}; test PCC {test_pcc:.4f}", flush=True)

    result = {
        "protocol": {
            "outer_drug_folds": 5,
            "seed": 2027,
            "inner_validation_fraction": 0.2,
            "pca_components_per_branch": d,
            "pca_uses_labels": False,
            "loss": "mean squared error on standardized log-IC50",
            "optimizer": "AdamW",
            "selection_metric": "mean per-drug Pearson on inner held-out drugs",
            "early_stopping_patience": 4,
            "max_epochs": args.max_epochs,
            "config_grid": configs,
        },
        "folds": audit,
        "summary": summarize(R, mask, predictions),
    }
    output = Path(args.out)
    if not output.is_absolute():
        output = CODE / output
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2))
    np.save(output.with_suffix(".npy"), predictions)
    print(json.dumps(result["summary"] | {"per_drug_pcc": "omitted"}, indent=2))
    print("saved", output)


if __name__ == "__main__":
    main()
