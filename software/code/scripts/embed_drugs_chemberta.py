"""Extract frozen ChemBERTa-2 CLS embeddings for drug SMILES.

Usage:
    python scripts/embed_drugs_chemberta.py \
        --checkpoint embeddings/chemberta2 \
        --smiles data/processed/gdsc2.npz (drug_smiles field) \
        --out embeddings/drug_chemberta.npy
"""
import argparse
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModel, AutoTokenizer


def embed_smiles(smiles_list, model, tokenizer, batch_size=64, device="cpu"):
    model = model.to(device)
    embs = np.zeros((len(smiles_list), model.config.hidden_size),
                    dtype=np.float32)
    for start in range(0, len(smiles_list), batch_size):
        batch = smiles_list[start:start + batch_size]
        enc = tokenizer(batch, return_tensors="pt", padding=True,
                        truncation=True, max_length=512)
        enc = {k: v.to(device) for k, v in enc.items()}
        with torch.no_grad():
            out = model(**enc, output_hidden_states=False)
        cls = out.last_hidden_state[:, 0, :].cpu().numpy()
        embs[start:start + len(batch)] = cls
    embs = embs / np.maximum(np.linalg.norm(embs, axis=1, keepdims=True), 1e-12)
    return embs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--smiles", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--batch-size", type=int, default=64)
    args = ap.parse_args()

    tokenizer = AutoTokenizer.from_pretrained(args.checkpoint)
    model = AutoModel.from_pretrained(args.checkpoint)
    model.eval()

    path = Path(args.smiles)
    if path.suffix == ".npz":
        d = np.load(path, allow_pickle=True)
        smiles = [str(s) for s in d["drug_smiles"]]
    else:
        smiles = [line.strip() for line in open(path) if line.strip()]

    print("embedding", len(smiles), "SMILES")
    embs = embed_smiles(smiles, model, tokenizer,
                        batch_size=args.batch_size, device=args.device)
    np.save(args.out, embs)
    print("saved", args.out, embs.shape)


if __name__ == "__main__":
    main()
