"""Build a hybrid 956-cell expression matrix.

941 cells from the GDSC RMA archive (microarray) + 15 GDSC cells that only
exist in DepMap 24Q2 (RNA-seq). All cells are rank-normalized per cell over
the shared set of landmark genes, so the rank transform removes
platform-specific scale differences.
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


def mygene_symbols(genes):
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
            except Exception:
                time.sleep(5)
        time.sleep(0.3)
    return mapping


def main():
    landmark = [g.strip() for g in open("data/raw/l1000_landmark_genes.txt")
                if g.strip()]
    d = np.load("data/processed/gdsc2.npz", allow_pickle=True)
    d_order = [int(c) for c in d["cell_cosmic_ids"]]

    # ---- RMA (941 cells) ----
    rma_path = Path("data/raw/sanger1018_rma.txt.gz")
    with gzip.open(rma_path, "rt") as f:
        header = f.readline().strip().split("\t")
        genes = []
        rows = []
        for line in f:
            parts = line.split("\t")
            genes.append(parts[0])
            rows.append(parts[1:])
    cosmic_cols = [int(c) for c in header[1:]]
    ens2sym = mygene_symbols(genes)
    sym2idx = {}
    for gi, g in enumerate(genes):
        s = ens2sym.get(g)
        if s:
            sym2idx.setdefault(s, gi)

    # ---- DepMap (15 extra cells) ----
    dep_header = pd.read_csv(
        "data/raw/depmap/OmicsExpressionProteinCodingGenesTPMLogp1.csv",
        nrows=0)
    dep_cols = list(dep_header.columns)
    dep_gene_cols = {}
    for c in dep_cols:
        sym = str(c).split(" ")[0].strip()
        if sym in set(landmark):
            dep_gene_cols[sym] = c

    # shared genes present in both sources
    shared = [g for g in landmark if g in sym2idx and g in dep_gene_cols]
    print("shared landmark genes:", len(shared))
    Path("data/raw/l1000_shared_genes.txt").write_text("\n".join(shared))

    rma_ids = set(cosmic_cols)
    dep_expr = pd.read_csv(
        "data/raw/depmap/OmicsExpressionProteinCodingGenesTPMLogp1.csv",
        usecols=["Unnamed: 0"] + [dep_gene_cols[g] for g in shared],
        index_col=0)
    model = pd.read_csv("data/raw/depmap/Model.csv")
    model["COSMICID"] = pd.to_numeric(model["COSMICID"], errors="coerce")
    model = model.dropna(subset=["COSMICID"])
    model = model.drop_duplicates(subset=["COSMICID"], keep="first")
    cosmic_to_model = dict(zip(model["COSMICID"].astype(int), model["ModelID"]))

    # assemble in gdsc2.npz order; for each cell pick RMA if available else DepMap
    Z = np.zeros((len(d_order), len(shared)))
    src = np.zeros(len(d_order), dtype=int)  # 0=rma, 1=depmap, 2=missing
    for r, cid in enumerate(d_order):
        if cid in rma_ids:
            ci = cosmic_cols.index(cid)
            for j, g in enumerate(shared):
                Z[r, j] = float(rows[sym2idx[g]][ci])
            src[r] = 0
        else:
            mid = cosmic_to_model.get(cid)
            if mid is not None and mid in dep_expr.index:
                for j, g in enumerate(shared):
                    Z[r, j] = float(dep_expr.loc[mid, dep_gene_cols[g]])
                src[r] = 1
            else:
                src[r] = 2
    keep = src < 2
    print("cells: rma", (src == 0).sum(), "depmap-only",
          (src == 1).sum(), "missing", (src == 2).sum())

    Z = Z[keep]
    # rank-normalize per cell over shared genes
    Z = pd.DataFrame(Z).rank(axis=1, method="average").values / len(shared)
    Z = Z.astype(np.float32)
    cells_ok = [d_order[i] for i in range(len(d_order)) if keep[i]]

    np.savez_compressed("data/processed/gdsc2_expr_hybrid.npz",
                        Zexpr=Z, cosmic_ids=np.array(cells_ok, dtype=np.int64))
    print("saved gdsc2_expr_hybrid.npz", Z.shape)

    R = d["R"]
    mask = d["mask"]
    idx = [d_order.index(c) for c in cells_ok]
    np.savez_compressed("data/processed/gdsc2_hybrid.npz",
                        R=R[idx].astype(np.float64),
                        mask=mask[idx].astype(np.float64),
                        cell_cosmic_ids=np.array(cells_ok, dtype=np.int64),
                        cell_names=d["cell_names"][idx],
                        drug_ids=d["drug_ids"], drug_names=d["drug_names"],
                        drug_smiles=d["drug_smiles"])
    print("saved gdsc2_hybrid.npz", R[idx].shape,
          "density", round(mask[idx].mean(), 4))


if __name__ == "__main__":
    main()
