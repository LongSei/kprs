"""Data loading and preprocessing for K-PRS.

Sources:
- GDSC1/GDSC2 fitted dose response (Sanger release 8.5)
- screened compounds (Sanger release 8.5)
- DepMap 24Q2 Model.csv + OmicsExpressionProteinCodingGenesTPMLogp1.csv
- L1000 landmark genes (GSE92742 gene info)
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

RAW = Path(__file__).resolve().parents[1] / "data" / "raw"
PROC = Path(__file__).resolve().parents[1] / "data" / "processed"


def load_gdsc(csv_path: str | Path, dataset: str = "GDSC2") -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Load a fitted dose-response CSV.

    Returns (R, mask, meta) where R is the pivot of mean LN_IC50 per
    (cell line, drug), mask the observation indicator, and meta holds the
    mapping tables (cells, drugs).
    """
    df = pd.read_csv(csv_path)
    df = df[df["DATASET"] == dataset].copy()
    # average replicates per (cell, drug)
    g = (df.groupby(["COSMIC_ID", "DRUG_ID"], as_index=False)
           .agg(LN_IC50=("LN_IC50", "mean"),
                CELL_LINE_NAME=("CELL_LINE_NAME", "first"),
                DRUG_NAME=("DRUG_NAME", "first")))
    R = g.pivot(index="COSMIC_ID", columns="DRUG_ID", values="LN_IC50")
    mask = R.notna().astype(float)
    R_filled = R.fillna(0.0)
    cells = pd.DataFrame({
        "COSMIC_ID": R.index.values,
        "CELL_LINE_NAME": [g[g["COSMIC_ID"] == c]["CELL_LINE_NAME"].iloc[0]
                           for c in R.index],
    }).set_index("COSMIC_ID")
    drugs = pd.DataFrame({
        "DRUG_ID": R.columns.values,
        "DRUG_NAME": [g[g["DRUG_ID"] == d]["DRUG_NAME"].iloc[0]
                      for d in R.columns],
    }).set_index("DRUG_ID")
    return R_filled, mask, (cells, drugs)


def load_smiles_from_pubchem(drug_names: list[str],
                             cache_path: str | Path | None = None,
                             pause: float = 0.25) -> dict[str, str]:
    """Fetch canonical SMILES for drug names via PubChem (cached)."""
    cache_path = Path(cache_path) if cache_path else RAW / "smiles_cache.json"
    cache: dict[str, str] = {}
    if cache_path.exists():
        try:
            cache = json.loads(cache_path.read_text())
        except Exception:
            cache = {}
    import pubchempy as pcp
    missing = [n for n in drug_names if n not in cache or not cache[n]]
    for i, name in enumerate(missing):
        try:
            compounds = pcp.get_compounds(name, "name", record_type="cid")
            if compounds:
                c = pcp.get_compounds(compounds[0].cid, "cid",
                                      record_type="cid")
                if c:
                    cache[name] = c[0].canonical_smiles or ""
                    if cache[name]:
                        cache_path.write_text(json.dumps(cache, indent=1))
                        continue
        except Exception:
            pass
        cache[name] = ""
        time.sleep(pause) if (i % 10 == 9) else None
    cache_path.write_text(json.dumps(cache, indent=1))
    return cache


def load_smiles_from_chembl(drug_names: list[str],
                            cache_path: str | Path | None = None,
                            pause: float = 0.4) -> dict[str, str]:
    """Fetch canonical SMILES for drug names via the ChEMBL API (cached).

    Prefers exact pref_name match, else best search hit. Returns name->SMILES.
    """
    import urllib.parse
    import urllib.request

    cache_path = Path(cache_path) if cache_path else RAW / "gdsc/smiles_cache.json"
    cache: dict[str, str] = {}
    if cache_path.exists():
        try:
            cache = json.loads(cache_path.read_text())
        except Exception:
            cache = {}

    def query(name: str) -> str:
        q = urllib.parse.quote(name)
        url = (f"https://www.ebi.ac.uk/chembl/api/data/molecule/search.json"
               f"?q={q}&limit=5")
        req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, timeout=20) as r:
            data = json.loads(r.read().decode())
        for mol in data.get("molecules", []):
            pref = (mol.get("pref_name") or "").upper()
            smi = (mol.get("molecule_structures") or {}).get(
                "canonical_smiles", "")
            if smi and pref == name.upper():
                return smi
        for mol in data.get("molecules", []):
            smi = (mol.get("molecule_structures") or {}).get(
                "canonical_smiles", "")
            if smi:
                return smi
        return ""

    missing = [n for n in drug_names if n not in cache or not cache[n]]
    for i, name in enumerate(missing):
        try:
            cache[name] = query(name)
        except Exception:
            cache[name] = ""
        if cache[name]:
            cache_path.write_text(json.dumps(cache, indent=1))
        time.sleep(pause)
    cache_path.write_text(json.dumps(cache, indent=1))
    return cache


def load_depmap_expression(expr_path: str | Path,
                           landmark_genes: list[str],
                           model_path: str | Path | None = None,
                           ) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load DepMap expression and subset to landmark genes.

    Returns (expr_landmark (genes x models), model_map indexed by ModelID).
    """
    expr = pd.read_csv(expr_path, index_col=0)          # genes x models
    genes = [g for g in landmark_genes if g in expr.index]
    missing = len(landmark_genes) - len(genes)
    if missing:
        print(f"[data] {missing}/{len(landmark_genes)} landmark genes not in "
              f"DepMap expression matrix")
    expr_lm = expr.loc[genes]
    model = pd.read_csv(model_path, index_col="ModelID") if model_path else None
    return expr_lm, model


def rank_normalize_per_cell(expr: pd.DataFrame) -> pd.DataFrame:
    """Rank-normalize each cell (column) to [0, 1] (ascending ranks / n)."""
    out = expr.rank(axis=0, method="average") / expr.shape[0]
    return out.astype(np.float64)


def match_cells_to_models(gdsc_cosmic_ids: list[int], model: pd.DataFrame,
                          ) -> pd.DataFrame:
    """Map GDSC COSMIC IDs to DepMap ModelIDs using the COSMICID column."""
    model = model.copy()
    model["COSMICID"] = pd.to_numeric(model["COSMICID"], errors="coerce")
    m = model.dropna(subset=["COSMICID"]).copy()
    m = m[~m.index.duplicated(keep="first")]
    m = m.set_index("COSMICID")
    gdsc_cosmic_ids = [int(c) for c in gdsc_cosmic_ids]
    hits = m[m.index.isin(gdsc_cosmic_ids)]
    return hits  # indexed by COSMICID, has ModelID as index name? handled by caller


def build_expression_matrix(R: pd.DataFrame, expr_lm: pd.DataFrame,
                            model: pd.DataFrame,
                            ) -> tuple[np.ndarray, list[int]]:
    """Build rank-normalized 978-gene expression matrix for GDSC cells.

    Rows of R are COSMIC IDs; expression columns are DepMap ModelIDs.
    Returns (Zexpr (n_cells, n_genes), cosmic_ids).
    """
    model = model.copy()
    model["COSMICID"] = pd.to_numeric(model["COSMICID"], errors="coerce")
    model = model.dropna(subset=["COSMICID"])
    model = model.drop_duplicates(subset=["COSMICID"], keep="first")
    cosmic_to_model = dict(zip(model["COSMICID"].astype(int), model.index))
    cells_ok = [c for c in R.index if int(c) in cosmic_to_model]
    missing = len(R.index) - len(cells_ok)
    if missing:
        print(f"[data] {missing} GDSC cell lines missing from DepMap")
    expr_sub = expr_lm[[cosmic_to_model[int(c)] for c in cells_ok]]
    expr_sub.columns = [str(c) for c in cells_ok]
    Z = rank_normalize_per_cell(expr_sub).T      # (n_cells, n_genes)
    return Z.values.astype(np.float64), cells_ok


def save_processed(name: str, **arrays) -> Path:
    PROC.mkdir(parents=True, exist_ok=True)
    path = PROC / f"{name}.npz"
    np.savez_compressed(path, **arrays)
    return path
