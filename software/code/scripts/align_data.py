"""Align GDSC2 R/mask to the cells with expression data."""
import numpy as np

d = np.load("data/processed/gdsc2.npz", allow_pickle=True)
expr = np.load("data/processed/gdsc2_expr.npz", allow_pickle=True)
cosmic_ids = d["cell_cosmic_ids"].tolist()
expr_ids = expr["cosmic_ids"].tolist()
idx = [cosmic_ids.index(c) for c in expr_ids]
R = d["R"][idx]
mask = d["mask"][idx]
print("aligned R", R.shape, "density", round(mask.mean(), 4))
np.savez_compressed(
    "data/processed/gdsc2_subset.npz",
    R=R.astype(np.float64),
    mask=mask.astype(np.float64),
    cell_cosmic_ids=np.array(expr_ids, dtype=np.int64),
    cell_names=d["cell_names"][idx],
    drug_ids=d["drug_ids"],
    drug_names=d["drug_names"],
    drug_smiles=d["drug_smiles"],
)
print("saved data/processed/gdsc2_subset.npz")
