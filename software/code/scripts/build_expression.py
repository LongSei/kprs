"""Build the rank-normalized 978-landmark-gene expression matrix for GDSC cells.

DepMap expression files are transposed: rows = ModelIDs (first column,
unnamed), columns = genes named "SYMBOL (ENTREZ)". We subset the columns to
the L1000 landmark genes, map GDSC COSMIC IDs to DepMap ModelIDs, and
rank-normalize each cell to [0,1].

Input: DepMap Model.csv + OmicsExpressionProteinCodingGenesTPMLogp1*.csv
Output: data/processed/gdsc2_expr.npz (Zexpr: n_cells x 978, cosmic_ids)
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def gene_symbol_from_column(col: str) -> str:
    """'TSPAN6 (7105)' -> 'TSPAN6'."""
    return str(col).split(" ")[0].strip()


def main():
    d = np.load("data/processed/gdsc2.npz", allow_pickle=True)
    cosmic_ids = [int(c) for c in d["cell_cosmic_ids"]]
    landmark = [g.strip() for g in open("data/raw/l1000_landmark_genes.txt")
                if g.strip()]
    landmark_set = set(landmark)

    model = pd.read_csv("data/raw/depmap/Model.csv")
    model["COSMICID"] = pd.to_numeric(model["COSMICID"], errors="coerce")
    model = model.dropna(subset=["COSMICID"])
    model = model.drop_duplicates(subset=["COSMICID"], keep="first")
    cosmic_to_model = dict(zip(model["COSMICID"].astype(int), model["ModelID"]))
    cells_ok = [c for c in cosmic_ids if c in cosmic_to_model]
    print("GDSC cells with DepMap model:", len(cells_ok), "/", len(cosmic_ids))

    # read the expression matrix; only need landmark-gene columns
    expr_path = "data/raw/depmap/OmicsExpressionProteinCodingGenesTPMLogp1.csv"
    header = pd.read_csv(expr_path, nrows=0)
    cols = list(header.columns)
    landmark_cols = [c for c in cols
                     if gene_symbol_from_column(c) in landmark_set]
    missing = len(landmark_set) - len(set(gene_symbol_from_column(c)
                                          for c in landmark_cols))
    print("landmark columns found:", len(landmark_cols),
          "missing:", missing)
    usecols = [cols[0]] + landmark_cols  # first column = ModelID
    expr = pd.read_csv(expr_path, usecols=usecols, index_col=0)
    print("expression subset:", expr.shape)

    # keep only GDSC models present in the expression matrix
    present_models = set(expr.index)
    cells_ok = [c for c in cells_ok if cosmic_to_model[c] in present_models]
    print("GDSC cells in expression matrix:", len(cells_ok), "/", len(cosmic_ids))

    # reorder to landmark order, fill missing with column mean (rare)
    sym_map = {gene_symbol_from_column(c): c for c in landmark_cols}
    Z = np.zeros((len(cells_ok), len(landmark)))
    for j, g in enumerate(landmark):
        if g in sym_map:
            Z[:, j] = expr[sym_map[g]].reindex(
                [cosmic_to_model[c] for c in cells_ok]).values
        else:
            Z[:, j] = expr.mean(axis=1).reindex(
                [cosmic_to_model[c] for c in cells_ok]).values
    # rank-normalize per cell to [0,1]
    Z = pd.DataFrame(Z).rank(axis=1, method="average").values / len(landmark)
    Z = Z.astype(np.float64)

    np.savez_compressed("data/processed/gdsc2_expr.npz",
                        Zexpr=Z.astype(np.float32),
                        cosmic_ids=np.array(cells_ok, dtype=np.int64))
    print("saved data/processed/gdsc2_expr.npz", Z.shape)


if __name__ == "__main__":
    main()
