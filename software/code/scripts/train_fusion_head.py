"""Trained interaction fusion head on frozen embeddings (FUSED-class control).

Identical frozen scGPT + ChemBERTa/ECFP4 features, but a trainable interaction
head -- two linear-ReLU projections and an MLP over [h_c, h_d, h_c * h_d] -- is
fitted to IC50 labels under Leave-One-Drug-Out, with PyTorch on MPS/CPU (or
GPU). There is no attention module here; an earlier version of this docstring
called it cross-attention, which was wrong.

WARNING: any result produced before the training-pair loop was fixed to range
over cell lines instead of drugs is invalid, because the head was fitted on the
first ``m`` rows of the matrix only. The paper withdraws the affected run rather
than reporting an untuned rerun; see the grouped controls in the appendix for
the fusion-head comparison that is reported.

Usage:
    python scripts/train_fusion_head.py \
        --data data/processed/gdsc2_subset.npz \
        --cell-embeddings embeddings/cell_scgpt_v2.npy \
        --drug-embeddings embeddings/drug_chemberta.npy \
        --out results/fusion_head_preds.npy --device mps
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from kprs.nw import evaluate_lodo  # noqa: E402


class FusionHead(nn.Module):
    """Interaction-aware MLP head over frozen cell and drug embeddings."""

    def __init__(self, d_cell, d_drug, hidden=256, dropout=0.1):
        super().__init__()
        self.cell_proj = nn.Linear(d_cell, hidden)
        self.drug_proj = nn.Linear(d_drug, hidden)
        self.mlp = nn.Sequential(
            nn.Linear(3 * hidden, hidden),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, hidden // 2),
            nn.ReLU(),
            nn.Linear(hidden // 2, 1),
        )

    def forward(self, zc, zd):
        hc = self.cell_proj(zc)
        hd = self.drug_proj(zd)
        h = torch.cat([hc, hd, hc * hd], dim=-1)
        return self.mlp(h).squeeze(-1)


def train_fold(Zc, Zd, R, mask, fold_j, device, epochs=40, bs=4096,
               lr=1e-3, wd=1e-4, seed=0):
    torch.manual_seed(seed)
    other = np.flatnonzero(np.arange(Zd.shape[0]) != fold_j)
    pairs = np.array([(i, k) for k in other for i in range(Zc.shape[0])
                      if mask[i, k]], dtype=np.int64)
    Xc = torch.from_numpy(Zc[pairs[:, 0]]).float().to(device)
    Xd = torch.from_numpy(Zd[pairs[:, 1]]).float().to(device)
    y = torch.from_numpy(R[pairs[:, 0], pairs[:, 1]]).float().to(device)

    model = FusionHead(Zc.shape[1], Zd.shape[1]).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    lossf = nn.MSELoss()
    n = len(pairs)
    for epoch in range(epochs):
        perm = torch.randperm(n, device=device)
        total = 0.0
        for s in range(0, n, bs):
            idx = perm[s:s + bs]
            out = model(Xc[idx], Xd[idx])
            loss = lossf(out, y[idx])
            opt.zero_grad()
            loss.backward()
            opt.step()
            total += loss.item() * len(idx)
        if (epoch + 1) % 10 == 0:
            print(f"  fold {fold_j} epoch {epoch+1}/{epochs} "
                  f"mse={total/n:.4f}", flush=True)
    model.eval()
    preds = np.full(Zc.shape[0], np.nan)
    with torch.no_grad():
        for i in range(Zc.shape[0]):
            if mask[i, fold_j]:
                zc = torch.from_numpy(Zc[i:i + 1]).float().to(device)
                zd = torch.from_numpy(Zd[fold_j:fold_j + 1]).float().to(device)
                preds[i] = model(zc, zd).item()
    return preds


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--cell-embeddings", required=True)
    ap.add_argument("--drug-embeddings", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--device", default="mps")
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    d = np.load(args.data, allow_pickle=True)
    R, mask = d["R"], d["mask"]
    Zc = np.load(args.cell_embeddings).astype(np.float32)
    Zd = np.load(args.drug_embeddings).astype(np.float32)

    n, m = R.shape
    preds = np.full((n, m), np.nan)
    for j in range(m):
        preds[:, j] = train_fold(Zc, Zd, R, mask, j, args.device,
                                 epochs=args.epochs)
    res = evaluate_lodo(R, mask, preds)
    print(f"\nFusion head LODO: PCC={res.mean_pcc:.4f} "
          f"median={res.median_pcc:.4f} rmse={res.rmse:.3f} "
          f"sigma_drug={res.sigma_drug:.4f}")
    np.save(args.out, preds)
    print("saved", args.out)


if __name__ == "__main__":
    main()
