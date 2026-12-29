"""Build processed GDSC2 dataset: R matrix, mask, drug names, SMILES cache."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from kprs.data import (load_gdsc, load_smiles_from_chembl,  # noqa: E402
                       save_processed)

RAW = Path("data/raw")


def main():
    R, mask, (cells, drugs) = load_gdsc(
        RAW / "gdsc/GDSC2_fitted_dose_response_27Oct23.csv", dataset="GDSC2")
    print("R", R.shape, "density",
          round(mask.values.sum() / mask.size, 4))
    print("cells", len(cells), "drugs", len(drugs))

    # SMILES via ChEMBL (cached); PubChem is blocked in some regions
    smiles = load_smiles_from_chembl(
        drugs["DRUG_NAME"].tolist(),
        cache_path=RAW / "gdsc/smiles_cache.json")
    n_ok = sum(1 for v in smiles.values() if v)
    print(f"SMILES resolved: {n_ok}/{len(smiles)}")

    drug_smiles = [smiles.get(n, "") for n in drugs["DRUG_NAME"]]
    save_processed(
        "gdsc2",
        R=R.values.astype(np.float64),
        mask=mask.values.astype(np.float64),
        cell_cosmic_ids=np.array(R.index, dtype=np.int64),
        cell_names=np.array(cells["CELL_LINE_NAME"].values),
        drug_ids=np.array(R.columns, dtype=np.int64),
        drug_names=np.array(drugs["DRUG_NAME"].values),
        drug_smiles=np.array(drug_smiles),
    )
    print("saved data/processed/gdsc2.npz")


if __name__ == "__main__":
    main()
