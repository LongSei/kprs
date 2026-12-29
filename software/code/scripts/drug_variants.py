"""Drug feature and kernel-design variants for K-PRS v4."""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from kprs.nw import predict_lodo, evaluate_lodo  # noqa: E402
from kprs.kernels import median_bandwidth  # noqa: E402
from kprs.metrics import bootstrap_ci  # noqa: E402


def ecfp_features(smiles, radius=2, nbits=2048):
    from rdkit import Chem
    from rdkit.Chem import AllChem
    from rdkit.DataStructs import ConvertToNumpyArray
    fps = []
    for s in smiles:
        mol = Chem.MolFromSmiles(s) if s else None
        arr = np.zeros(nbits)
        if mol:
            fp = AllChem.GetMorganFingerprintAsBitVect(mol, radius, nBits=nbits)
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


def score(name, Zc, Zd, R, mask, prior=None, eps=0.05):
    sigmas = (median_bandwidth(Zc), median_bandwidth(Zd))
    preds, _ = predict_lodo(Zc, Zd, R, mask, sigmas=sigmas,
                            drug_prior=prior, eps=eps)
    res = evaluate_lodo(R, mask, preds)
    ci = bootstrap_ci(res.per_drug_pcc, seed=0)
    print(f"{name:38s} PCC {res.mean_pcc:.4f} [{ci[0]:.4f},{ci[1]:.4f}] "
          f"rmse {res.rmse:.3f}")
    return res.mean_pcc


def main():
    d = np.load("data/processed/gdsc2_subset.npz", allow_pickle=True)
    R, mask = d["R"], d["mask"]
    Zc = np.load("embeddings/cell_scgpt_v2.npy")
    P = pathway_prior(d)
    smiles = [str(s) for s in
              np.load("data/processed/drug_smiles_final.npy", allow_pickle=True)]
    Zchem = np.load("embeddings/drug_chemberta.npy")
    Zchem = Zchem / np.maximum(np.linalg.norm(Zchem, axis=1, keepdims=True),
                               1e-12)

    out = {}
    # --- drug feature variants (all with pathway prior eps=0.05) ---
    for radius, nbits in [(2, 2048), (3, 2048), (2, 4096)]:
        Zd = ecfp_features(smiles, radius=radius, nbits=nbits)
        out[f"ecfp_r{radius}_b{nbits}"] = score(
            f"ECFP r={radius} bits={nbits}", Zc, Zd, R, mask, P)
    # concatenate ECFP4 + ChemBERTa
    Zecfp = ecfp_features(smiles)
    Zd_cat = np.hstack([Zecfp, Zchem])
    Zd_cat = Zd_cat / np.maximum(np.linalg.norm(Zd_cat, axis=1, keepdims=True),
                                 1e-12)
    out["ecfp4_chemberta_cat"] = score("ECFP4+ChemBERTa concat",
                                       Zc, Zd_cat, R, mask, P)
    # average kernel: use sqrt of product? -> equivalently average features
    out["chemberta"] = score("ChemBERTa", Zc, Zchem, R, mask, P)

    # --- pathway combination variants (ECFP4) ---
    Zd = Zecfp
    # multiplicative (current): kd = k_chem * (P + eps(1-P))
    out["pathway_mult_eps005"] = out["ecfp_r2_b2048"]
    for eps in [0.01, 0.02, 0.1]:
        out[f"pathway_mult_eps{eps}"] = score(
            f"ECFP4 pathway mult eps={eps}", Zc, Zd, R, mask, P, eps=eps)
    # additive: kd = k_chem + lam * P  (lam sweep)
    from kprs.kernels import rbf_cosine_kernel
    sd = median_bandwidth(Zd)
    for lam in [0.5, 1.0, 2.0, 5.0]:
        # implement via drug_prior trick is multiplicative only; do manual
        # additive by building a combined prior: not supported; use custom
        # prediction with additive drug kernel below
        pass

    # additive pathway implemented manually (self-cell limit):
    def additive_pred(lam):
        n, m = R.shape
        preds = np.full((n, m), np.nan)
        for j in range(m):
            other = np.delete(np.arange(m), j)
            w = rbf_cosine_kernel(Zd[j:j+1], Zd[other], sd).ravel()
            w = w + lam * P[j][other]
            den = mask[:, other] @ w
            num = R[:, other] @ w
            preds[:, j] = np.where(den > 0, num / np.maximum(den, 1e-12),
                                   np.nan)
        return preds

    for lam in [0.5, 1.0, 2.0, 5.0]:
        preds = additive_pred(lam)
        res = evaluate_lodo(R, mask, preds)
        ci = bootstrap_ci(res.per_drug_pcc, seed=0)
        print(f"ECFP4 additive pathway lam={lam:<4} PCC {res.mean_pcc:.4f} "
              f"[{ci[0]:.4f},{ci[1]:.4f}]")
        out[f"pathway_add_lam{lam}"] = res.mean_pcc

    json.dump(out, open("results/drug_variants.json", "w"), indent=2)
    print("saved results/drug_variants.json")


if __name__ == "__main__":
    main()
