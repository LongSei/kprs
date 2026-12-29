"""Second-pass SMILES resolution for drugs missing from ChEMBL name search.

Uses the SYNONYMS column of screened_compounds_rel_8.5.csv as additional
queries, hardcodes a few inorganic drugs, and reports which drugs remain
unresolved (internal Sanger tool compounds without public structures).
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from kprs.data import load_smiles_from_chembl  # noqa: E402

HARDCODE = {
    "Cisplatin": "[NH3][Pt]([NH3])(Cl)Cl",
    "Carboplatin": "O=C1O[Pt](N)(N)OC1=O",
    "Oxaliplatin": "O=C1O[Pt](N)(N)OC1=O.O=C(O)CC(O)=O",
}


def main():
    d = np.load("data/processed/gdsc2.npz", allow_pickle=True)
    names = [str(s) for s in d["drug_names"]]
    smiles = [str(s) for s in d["drug_smiles"]]
    missing = sorted({n for n, s in zip(names, smiles) if not s})
    print("missing before:", len(missing))

    comp = pd.read_csv("data/raw/gdsc/screened_compounds_rel_8.5.csv")
    comp["DRUG_NAME"] = comp["DRUG_NAME"].astype(str).str.strip()
    comp = comp.drop_duplicates("DRUG_NAME")

    queries = {}
    for m in missing:
        if m in HARDCODE:
            continue
        row = comp[comp.DRUG_NAME == m]
        if len(row):
            syn = str(row.iloc[0].get("SYNONYMS", "") or "")
            syns = [s.strip() for s in syn.split(",") if s.strip()]
            # prefer the longest synonym (most specific IUPAC name)
            syns.sort(key=len, reverse=True)
            queries[m] = syns[:3]

    cache_path = Path("data/raw/gdsc/smiles_cache.json")
    cache = json.loads(cache_path.read_text()) if cache_path.exists() else {}
    resolved = {}
    for m, syns in queries.items():
        found = ""
        for q in syns:
            if q == m or len(q) < 4:
                continue
            try:
                r = load_smiles_from_chembl([q], cache_path=cache_path, pause=0.3)
                if r.get(q):
                    found = r[q]
                    break
            except Exception:
                continue
        if found:
            resolved[m] = found
            cache[m] = found

    # hardcoded inorganic drugs
    for m, smi in HARDCODE.items():
        if m in missing:
            resolved[m] = smi
            cache[m] = smi

    cache_path.write_text(json.dumps(cache, indent=1))

    # write the resolved map for the next build step
    out = Path("data/raw/gdsc/smiles_resolved_extra.json")
    out.write_text(json.dumps(resolved, indent=1))
    still_missing = [m for m in missing if m not in resolved]
    print("resolved extra:", len(resolved), "still missing:", len(still_missing))
    print(still_missing)


if __name__ == "__main__":
    main()
