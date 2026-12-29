"""GDSC1 head-to-head: expression, SMILES, and K-PRS evaluation."""
import json
import sys
import time
import urllib.request
import urllib.parse
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def chembl_smiles(name: str) -> str:
    """Query ChEMBL for a canonical SMILES by name/synonym."""
    base = "https://www.ebi.ac.uk/chembl/api/data/molecule/search.json?"
    q = urllib.parse.urlencode({"q": name, "limit": 1})
    try:
        req = urllib.request.Request(base + q, headers={"Accept": "application/json"})
        r = urllib.request.urlopen(req, timeout=30)
        data = json.loads(r.read())
        mols = data.get("molecules", [])
        if mols and "molecule_structures" in mols[0]:
            return mols[0]["molecule_structures"].get("canonical_smiles", "")
    except Exception:
        pass
    return ""


def build_gdsc1_expression(gdsc1_cosmic):
    """Rank-normalized RMA expression for GDSC1 cells."""
    import gzip
    from scripts.build_expression_hybrid import mygene_symbols
    landmark = [g.strip() for g in open("data/raw/l1000_landmark_genes.txt")
                if g.strip()]
    with gzip.open("data/raw/sanger1018_rma.txt.gz", "rt") as f:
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
    present = [g for g in landmark if g in sym2idx]
    cells_ok = [c for c in gdsc1_cosmic if c in set(cosmic_cols)]
    Z = np.zeros((len(cells_ok), len(present)))
    for j, g in enumerate(present):
        gi = sym2idx[g]
        for r, c in enumerate(cells_ok):
            Z[r, j] = float(rows[gi][cosmic_cols.index(c)])
    Z = pd.DataFrame(Z).rank(axis=1, method="average").values / len(present)
    return Z.astype(np.float32), cells_ok, present


def ecfp4(smiles_list):
    from rdkit import Chem
    from rdkit.Chem import AllChem
    from rdkit.DataStructs import ConvertToNumpyArray
    fps = []
    for s in smiles_list:
        mol = Chem.MolFromSmiles(s) if s else None
        arr = np.zeros(2048)
        if mol:
            fp = AllChem.GetMorganFingerprintAsBitVect(mol, 2, nBits=2048)
            ConvertToNumpyArray(fp, arr)
        fps.append(arr)
    Z = np.array(fps, dtype=np.float64)
    return Z / np.maximum(np.linalg.norm(Z, axis=1, keepdims=True), 1e-12)


def main():
    d1 = np.load("data/processed/gdsc1.npz", allow_pickle=True)
    gdsc2 = np.load("data/processed/gdsc2.npz", allow_pickle=True)
    R1, mask1 = d1["R"], d1["mask"]
    drug_ids1 = [int(x) for x in d1["drug_ids"]]

    # drug SMILES: from GDSC2 where shared, else ChEMBL by name
    gdsc2_ids = list(gdsc2["drug_ids"])
    gdsc2_smiles = [str(s) for s in gdsc2["drug_smiles"]]
    id2smiles = dict(zip([int(x) for x in gdsc2_ids], gdsc2_smiles))
    comp = pd.read_csv("data/raw/gdsc/screened_compounds_rel_8.2.csv")
    comp["DRUG_ID"] = pd.to_numeric(comp["DRUG_ID"], errors="coerce")
    name_map = dict(zip(comp["DRUG_ID"], comp["DRUG_NAME"].astype(str)))
    smiles1 = []
    missing = 0
    for dj in drug_ids1:
        s = id2smiles.get(dj, "")
        if not s:
            s = chembl_smiles(name_map.get(dj, str(dj)))
            if not s:
                missing += 1
            time.sleep(0.3)
        smiles1.append(s)
    print("GDSC1 SMILES: missing", missing, "/", len(smiles1))

    # cell expression
    gdsc1_cosmic = [int(c) for c in d1["cell_cosmic_ids"]]
    Zc, cells_ok, genes_used = build_gdsc1_expression(gdsc1_cosmic)
    print("GDSC1 cells with expression:", len(cells_ok), "/", len(gdsc1_cosmic))
    keep_cells = [i for i, c in enumerate(gdsc1_cosmic) if c in cells_ok]
    R1 = R1[keep_cells]
    mask1 = mask1[keep_cells]

    Zd = ecfp4(smiles1)
    # pathway prior
    pws = [comp.loc[comp["DRUG_ID"] == dj, "TARGET_PATHWAY"].fillna(
        "Unknown").iloc[0] if (comp["DRUG_ID"] == dj).any() else "Unknown"
           for dj in drug_ids1]
    P = np.array([[1.0 if pws[i] == pws[j] else 0.0
                   for j in range(len(pws))] for i in range(len(pws))])

    # fill NaN responses with 0 (mask encodes missingness)
    R1 = np.nan_to_num(R1, nan=0.0)
    np.savez_compressed("data/processed/gdsc1_eval.npz",
                        R=R1, mask=mask1, Zc=Zc, Zd=Zd,
                        cell_cosmic_ids=np.array(cells_ok, dtype=np.int64),
                        drug_ids=np.array(drug_ids1, dtype=np.int64))
    np.save("data/processed/gdsc1_pathway.npy", P)
    print("saved gdsc1_eval.npz", R1.shape, "Zd", Zd.shape)


if __name__ == "__main__":
    main()
