"""Build and evaluate the GDSC1 head-to-head protocol.

GDSC1_fitted_dose_response_24Jul22.csv -> R/mask matrix (LN_IC50), aligned
with RMA expression for cell features and ECFP4+ChemBERTa (where available)
for drug features, pathway prior from screened_compounds.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def main():
    df = pd.read_csv("data/raw/GDSC1_full_25Feb20.csv")
    df["DRUG_ID"] = pd.to_numeric(df["DRUG_ID"], errors="coerce")
    df["COSMIC_ID"] = pd.to_numeric(df["COSMIC_ID"], errors="coerce")
    df = df.dropna(subset=["DRUG_ID", "COSMIC_ID", "LN_IC50"])
    print("GDSC1 pairs:", len(df), "cells:", df["COSMIC_ID"].nunique(),
          "drugs:", df["DRUG_ID"].nunique())

    cells = sorted(df["COSMIC_ID"].unique())
    drugs = sorted(df["DRUG_ID"].unique())
    cell_idx = {c: i for i, c in enumerate(cells)}
    drug_idx = {dj: j for j, dj in enumerate(drugs)}
    R = np.full((len(cells), len(drugs)), np.nan)
    for row in df.itertuples(index=False):
        R[cell_idx[row.COSMIC_ID], drug_idx[row.DRUG_ID]] = row.LN_IC50
    mask = np.isfinite(R).astype(np.float64)
    print("matrix", R.shape, "density", round(mask.mean(), 4))

    np.savez_compressed(
        "data/processed/gdsc1.npz",
        R=R, mask=mask,
        cell_cosmic_ids=np.array(cells, dtype=np.int64),
        drug_ids=np.array(drugs, dtype=np.int64),
        drug_names=np.array([str(i) for i in drugs]),
        drug_smiles=np.array(["" for _ in drugs]))
    print("saved data/processed/gdsc1.npz")


if __name__ == "__main__":
    main()
