"""Inspect GDSC2 matrix dimensions and density."""
import pandas as pd

df = pd.read_csv("data/raw/gdsc/GDSC2_fitted_dose_response_27Oct23.csv")
df2 = df[df.DATASET == "GDSC2"]
print("rows", len(df2), "cells", df2.COSMIC_ID.nunique(),
      "drugs", df2.DRUG_ID.nunique())
g = df2.groupby(["COSMIC_ID", "DRUG_ID"], as_index=False).LN_IC50.mean()
R = g.pivot(index="COSMIC_ID", columns="DRUG_ID", values="LN_IC50")
print("pivot", R.shape,
      "density", round(R.notna().sum().sum() / (R.shape[0] * R.shape[1]), 4))
print("cell-drug pairs with replicates>1:",
      int((df2.groupby(["COSMIC_ID", "DRUG_ID"]).size() > 1).sum()))
print("drug ids head:", sorted(R.columns)[:5])
print("cell ids head:", sorted(R.index)[:5])
