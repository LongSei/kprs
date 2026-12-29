"""Main K-PRS LODO evaluation on GDSCv2.

Usage:
    python scripts/run_main.py \
        --data data/processed/gdsc2.npz \
        --cell-embeddings embeddings/cell_scgpt.npy \
        --drug-embeddings embeddings/drug_chemberta.npy \
        --out results/main_result.json
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from kprs.nw import predict_lodo, evaluate_lodo  # noqa: E402
from kprs.metrics import bootstrap_ci, per_drug_metrics  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--cell-embeddings", required=True)
    ap.add_argument("--drug-embeddings", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--pathway-file", default="data/raw/gdsc/screened_compounds_rel_8.5.csv")
    ap.add_argument("--pathway-eps", type=float, default=0.02)
    ap.add_argument("--ecfp4", action="store_true",
                    help="use ECFP4 fingerprints as drug features "
                         "(overrides --drug-embeddings)")
    args = ap.parse_args()

    d = np.load(args.data, allow_pickle=True)
    R, mask = d["R"], d["mask"]
    Zc = np.load(args.cell_embeddings)
    if args.ecfp4:
        from rdkit import Chem
        from rdkit.Chem import AllChem
        from rdkit.DataStructs import ConvertToNumpyArray
        smiles = [str(s) for s in
                  np.load("data/processed/drug_smiles_final.npy",
                          allow_pickle=True)]
        fps = []
        for s in smiles:
            mol = Chem.MolFromSmiles(s) if s else None
            arr = np.zeros(2048)
            if mol:
                fp = AllChem.GetMorganFingerprintAsBitVect(mol, 2, nBits=2048)
                ConvertToNumpyArray(fp, arr)
            fps.append(arr)
        Zd = np.array(fps, dtype=np.float64)
        Zd = Zd / np.maximum(np.linalg.norm(Zd, axis=1, keepdims=True), 1e-12)
        print("using ECFP4 drug features", Zd.shape)
    else:
        Zd = np.load(args.drug_embeddings)
    print("R", R.shape, "mask density", round(mask.mean(), 4))
    print("Zc", Zc.shape, "Zd", Zd.shape)

    # pathway prior kernel (indicator of shared TARGET_PATHWAY)
    drug_prior = None
    if Path(args.pathway_file).exists():
        import pandas as pd
        comp = pd.read_csv(args.pathway_file)
        comp["DRUG_ID"] = pd.to_numeric(comp["DRUG_ID"], errors="coerce")
        pw_map = dict(zip(comp["DRUG_ID"], comp["TARGET_PATHWAY"].fillna("Unknown")))
        pws = [pw_map.get(int(i), "Unknown") for i in d["drug_ids"]]
        P = np.array([[1.0 if pws[i] == pws[j] else 0.0
                       for j in range(len(pws))] for i in range(len(pws))])
        drug_prior = P
        print("pathway prior:", len(set(pws)), "unique pathways")

    t0 = time.time()
    preds, sigmas = predict_lodo(Zc, Zd, R, mask,
                                 drug_prior=drug_prior, eps=args.pathway_eps)
    fit_time = time.time() - t0
    res = evaluate_lodo(R, mask, preds)

    ci = bootstrap_ci(res.per_drug_pcc, seed=0)
    print(f"\n=== K-PRS LODO ===")
    print(f"mean PCC   : {res.mean_pcc:.4f}  (95% CI [{ci[0]:.4f}, {ci[1]:.4f}])")
    print(f"median PCC : {res.median_pcc:.4f}")
    print(f"sigma_drug : {res.sigma_drug:.4f}")
    print(f"mean Spearman: {res.mean_spearman:.4f}")
    print(f"RMSE       : {res.rmse:.4f}")
    print(f"bandwidths : sigma_c={sigmas[0]:.4f} sigma_d={sigmas[1]:.4f}")
    print(f"LODO sweep : {fit_time:.1f}s")

    out = {
        "mean_pcc": res.mean_pcc,
        "median_pcc": res.median_pcc,
        "sigma_drug": res.sigma_drug,
        "mean_spearman": res.mean_spearman,
        "rmse": res.rmse,
        "ci95": list(ci),
        "sigma_c": sigmas[0],
        "sigma_d": sigmas[1],
        "lodo_seconds": fit_time,
        "per_drug_pcc": res.per_drug_pcc.tolist(),
    }
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(out, indent=2))
    print("saved", args.out)


if __name__ == "__main__":
    main()
