"""Novelty-accuracy curves: per-drug LODO PCC vs drug novelty.

Drug novelty = 1 - max cosine similarity of the held-out drug's features to
any training drug. Bins drugs by novelty; reports mean PCC per bin for
K-PRS v4, the cell-mean baseline, and (if provided) a trained head.
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from kprs.nw import predict_lodo  # noqa: E402
from kprs.metrics import pearson, bootstrap_ci  # noqa: E402


def ecfp4_features(smiles):
    from rdkit import Chem
    from rdkit.Chem import AllChem
    from rdkit.DataStructs import ConvertToNumpyArray
    fps = []
    for s in smiles:
        mol = Chem.MolFromSmiles(s) if s else None
        arr = np.zeros(2048)
        if mol:
            fp = AllChem.GetMorganFingerprintAsBitVect(mol, 2, nBits=2048)
            ConvertToNumpyArray(fp, arr)
        fps.append(arr)
    Z = np.array(fps, dtype=np.float64)
    return Z / np.maximum(np.linalg.norm(Z, axis=1, keepdims=True), 1e-12)


def pathway_prior(d):
    import pandas as pd
    comp = pd.read_csv("data/raw/gdsc/screened_compounds_rel_8.5.csv")
    comp["DRUG_ID"] = pd.to_numeric(comp["DRUG_ID"], errors="coerce")
    pw = dict(zip(comp["DRUG_ID"], comp["TARGET_PATHWAY"].fillna("Unknown")))
    pws = [pw.get(int(i), "Unknown") for i in d["drug_ids"]]
    return np.array([[1.0 if pws[i] == pws[j] else 0.0
                      for j in range(len(pws))] for i in range(len(pws))])


def main():
    d = np.load("data/processed/gdsc2_subset.npz", allow_pickle=True)
    R, mask = d["R"], d["mask"]
    Zc = np.load("embeddings/cell_scgpt_v2.npy")
    smiles = [str(s) for s in
              np.load("data/processed/drug_smiles_final.npy", allow_pickle=True)]
    Zd = ecfp4_features(smiles)
    P = pathway_prior(d)

    preds_kprs, _ = predict_lodo(Zc, Zd, R, mask, drug_prior=P, eps=0.05)
    # cell-mean baseline
    from kprs.baselines import baseline_cell_mean
    preds_cm = baseline_cell_mean(R, mask)
    # trained head (ridge, same features)
    from kprs.baselines import baseline_trained_head
    preds_head = baseline_trained_head(Zc, Zd, R, mask, model="ridge",
                                       alpha=1.0)

    # novelty of each held-out drug = 1 - max cos-sim to training drugs
    novelty = np.zeros(Zd.shape[0])
    for j in range(Zd.shape[0]):
        other = np.delete(np.arange(Zd.shape[0]), j)
        novelty[j] = 1.0 - float((Zd[j] @ Zd[other].T).max())

    def per_drug_pcc(preds):
        out = []
        for j in range(Zd.shape[0]):
            sel = mask[:, j].astype(bool)
            p = pearson(R[sel, j], preds[sel, j])
            out.append(p if np.isfinite(p) else np.nan)
        return np.array(out)

    p_kprs, p_cm, p_head = (per_drug_pcc(preds_kprs),
                            per_drug_pcc(preds_cm), per_drug_pcc(preds_head))
    bins = np.quantile(novelty, [0, .25, .5, .75, 1.0])
    bins[-1] += 1e-9
    result = {"novelty": novelty.tolist(), "bins": bins.tolist(),
              "pcc_kprs": p_kprs.tolist(), "pcc_cm": p_cm.tolist(),
              "pcc_head": p_head.tolist(), "per_bin": {}}
    print(f"{'bin':<20} {'n':>4} {'K-PRS':>8} {'cell-mean':>10} {'trained':>8}")
    for b in range(4):
        sel = (novelty >= bins[b]) & (novelty < bins[b + 1])
        n = sel.sum()
        row = {"n": int(n),
               "kprs": float(np.nanmean(p_kprs[sel])),
               "cm": float(np.nanmean(p_cm[sel])),
               "head": float(np.nanmean(p_head[sel]))}
        result["per_bin"][str(b)] = row
        print(f"[{bins[b]:.3f},{bins[b+1]:.3f}) {n:4d} "
              f"{row['kprs']:8.3f} {row['cm']:10.3f} {row['head']:8.3f}")
    Path("results/novelty_curves.json").write_text(
        json.dumps(result, indent=2))
    print("saved results/novelty_curves.json")


if __name__ == "__main__":
    main()
