"""Build the 969-cell GDSC2 expression matrix from the GDSC RMA archive.

sanger1018_brainarray_ensemblgene_rma.txt.gz: Ensembl genes x COSMIC IDs
(release-7.0). Maps Ensembl -> symbol via mygene.info, subsets to the 978
L1000 landmark genes, aligns to GDSC2 cells, rank-normalizes per cell.
"""
import gzip
import json
import sys
import time
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def mygene_symbols(genes: list) -> dict:
    """Batch query mygene.info for Ensembl -> symbol."""
    mapping = {}
    for s in range(0, len(genes), 1000):
        chunk = genes[s:s + 1000]
        req = urllib.request.Request(
            "https://mygene.info/v3/query",
            data=json.dumps({"q": chunk, "scopes": "ensembl.gene",
                             "fields": "symbol", "size": len(chunk)}).encode(),
            headers={"Content-Type": "application/json"})
        for attempt in range(3):
            try:
                r = urllib.request.urlopen(req, timeout=60)
                for hit in json.loads(r.read()):
                    if "symbol" in hit and "query" in hit:
                        mapping[hit["query"]] = hit["symbol"]
                break
            except Exception as e:
                print("retry", attempt, e)
                time.sleep(5)
        time.sleep(0.3)
    return mapping


def main():
    rma_path = Path("data/raw/sanger1018_rma.txt.gz")
    landmark = [g.strip() for g in open("data/raw/l1000_landmark_genes.txt")
                if g.strip()]
    d = np.load("data/processed/gdsc2.npz", allow_pickle=True)
    gdsc_cosmic = set(int(c) for c in d["cell_cosmic_ids"])

    print("reading RMA...")
    with gzip.open(rma_path, "rt") as f:
        header = f.readline().strip().split("\t")
        genes = []
        rows = []
        for line in f:
            parts = line.split("\t")
            genes.append(parts[0])
            rows.append(parts[1:])
    cosmic_cols = [int(c) for c in header[1:]]
    print("genes", len(genes), "cells", len(cosmic_cols))

    print("mapping Ensembl -> symbol via mygene.info...")
    ens2sym = mygene_symbols(genes)
    print("mapped", len(ens2sym), "/", len(genes))

    sym2idx = {}
    for gi, g in enumerate(genes):
        s = ens2sym.get(g)
        if s:
            sym2idx.setdefault(s, gi)
    print("unique symbols:", len(sym2idx))

    # align cells: GDSC COSMIC order
    cell_idx = [cosmic_cols.index(c) for c in cosmic_cols if c in gdsc_cosmic]
    gdsc_order = [c for c in cosmic_cols if c in gdsc_cosmic]
    print("GDSC cells in RMA:", len(gdsc_order), "/", len(gdsc_cosmic))

    # map gdsc2.npz order -> RMA columns
    d_order = list(d["cell_cosmic_ids"])
    cols = []
    for c in d_order:
        if c in gdsc_order:
            cols.append(cosmic_cols.index(c))
    print("aligned to gdsc2 order:", len(cols))

    Z = np.zeros((len(cols), len(landmark)), dtype=np.float64)
    present = np.zeros(len(landmark), dtype=bool)
    for j, g in enumerate(landmark):
        if g in sym2idx:
            gi = sym2idx[g]
            for r, c in enumerate(cols):
                Z[r, j] = float(rows[gi][c])
            present[j] = True
    missing_genes = int((~present).sum())
    print("landmark genes missing:", missing_genes)
    # impute missing genes with the per-cell mean of present genes
    cell_mean = Z[:, present].mean(axis=1, keepdims=True)
    Z[:, ~present] = cell_mean

    # rank-normalize per cell to [0,1]
    Z = pd.DataFrame(Z).rank(axis=1, method="average").values / len(landmark)
    Z = Z.astype(np.float32)
    cells_ok = [d_order[i] for i in range(len(cols))]

    np.savez_compressed("data/processed/gdsc2_expr_full.npz",
                        Zexpr=Z, cosmic_ids=np.array(cells_ok, dtype=np.int64))
    print("saved gdsc2_expr_full.npz", Z.shape)

    # also save the aligned R/mask for the full 969 cells
    R = d["R"]
    mask = d["mask"]
    idx = [d_order.index(c) for c in cells_ok]
    np.savez_compressed("data/processed/gdsc2_full.npz",
                        R=R[idx].astype(np.float64),
                        mask=mask[idx].astype(np.float64),
                        cell_cosmic_ids=np.array(cells_ok, dtype=np.int64),
                        cell_names=d["cell_names"][idx],
                        drug_ids=d["drug_ids"], drug_names=d["drug_names"],
                        drug_smiles=d["drug_smiles"])
    print("saved gdsc2_full.npz", R[idx].shape,
          "density", round(mask[idx].mean(), 4))


if __name__ == "__main__":
    main()
