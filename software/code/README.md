# K-PRS — a matched control for cold-start drug response

Reference implementation for *"A Frozen Single-Cell Foundation Model
Contributes Nothing to Cold-Start Drug Response: A Matched-Control Study"*,
under review at the KDD 2027 AI for Sciences track.

An earlier version of this code supported an ICLR 2027 submission that argued
the method was the contribution. It was withdrawn, and the claim did not
survive its own controls: matching the information each method sees, the frozen
single-cell embedding is worth nothing over far cheaper inputs. What the code
now supports is that measurement.

K-PRS pairs two **frozen** encoders — scGPT (transcriptomes) and ChemBERTa-2
(SMILES) — with an RBF-cosine **product kernel** and a closed-form
**Nadaraya–Watson** estimator. No parameter is ever fit to IC50 labels. The
comparison that matters is against the controls in `kprs/baselines.py`, not
against the estimator's absolute correlation.

## Layout

```
kprs/            core library
  kernels.py       RBF-cosine / product kernels, pathway fallback, support scores
  nw.py            per-drug centering, vectorized NW, single/grouped LODO
  xai.py           exact representer weights, LOO sensitivity, counterfactual
                   gradient, true Lipschitz certificate, PGD
  conformal.py     pairwise diagnostics + max/quantile drug-block intervals
  baselines.py     zero-training controls + two-step KRR + trained heads
  metrics.py       PCC/Spearman/RMSE, bootstrap CI, novelty, cold-start EAUC
  synthetic.py     synthetic cold-start benchmark (memorization trap demo)
  data.py          GDSC / DepMap / L1000 / SMILES preprocessing
  figstyle.py      figure layout primitives; text is measured and refitted so it
                   cannot leave its box or sit on a border
  torchtext_compat.py  pure-Python Vocab shim for scgpt on macOS
scripts/         end-to-end pipelines
tests/           unit tests (synthetic-data only)
```

The Lean development lives outside this directory, in `../formal/`. It is part
of the full project and is **not** included in the public code release, so the
paths in this section will not resolve in that repository:

```
formal/
  KPRS/Kernel.lean       RBF-cosine identity, the 1/(2 sigma^2) gradient audit
  KPRS/PSD.lean          pathway prior, constructive Schur step, J - P counterexample
  KPRS/Estimator.lean    exact weights, masking, vectorised form, leave-one-out
  KPRS/Certificate.lean  ranking certificate and a tightness witness
  KPRS/Ambiguity.lean    cold-start non-identifiability and the minimax bound
  KPRS/Conformal.lean    order-statistic and level arithmetic
  Verify.lean            prints axiom dependencies of every cited theorem
  check.sh               lake build + axiom audit; fails on any sorryAx
```

Everything is stated over the reals with Mathlib, so the checked statements are the
paper's statements rather than integer analogues. `check.sh` reports 38 theorems, all
depending on exactly `propext`, `Classical.choice` and `Quot.sound`.

## Quick start

```bash
cd code
python3.11 -m venv .venv && .venv/bin/pip install -e '.[figures,test]'
# 1. download data (see scripts/build_gdsc2.py, scripts/download_data.sh)
# 2. build processed GDSC2 matrix + SMILES
.venv/bin/python scripts/build_gdsc2.py
# 3. frozen encoders
.venv/bin/python scripts/embed_cells_scgpt.py --checkpoint embeddings/scgpt_human \
    --expr data/processed/cell_expr.npy --genes data/raw/l1000_landmark_genes.txt \
    --out embeddings/cell_scgpt.npy
.venv/bin/python scripts/embed_drugs_chemberta.py --checkpoint embeddings/chemberta2 \
    --smiles data/processed/gdsc2.npz --out embeddings/drug_chemberta.npy
# 4. main LODO evaluation
.venv/bin/python scripts/run_main.py --data data/processed/gdsc2_full.npz \
    --cell-embeddings embeddings/cell_scgpt_full_avg.npy \
    --drug-embeddings embeddings/drug_ecfp4_chemberta_cat.npy \
    --pathway-eps 0.02 --out results/main_result_full.json
# 5. baselines, then every audit output on the SAME headline estimator
#    (pathway gate on, eps = 0.02, label-free global bandwidths): pairwise,
#    within-profile and simultaneous conformal, LOO faithfulness, and both
#    certificate threat models
.venv/bin/python scripts/run_baselines.py ...
.venv/bin/python scripts/run_xai_conformal.py --data data/processed/gdsc2_full.npz \
    --cell-embeddings embeddings/cell_scgpt_full_avg.npy \
    --drug-embeddings embeddings/drug_ecfp4_chemberta_cat.npy \
    --pathway-eps 0.02 --out results/xai_conformal_full.json
# 6. reviewer stress tests, matched five-fold controls, synthetic sweep
.venv/bin/python scripts/run_grouped_fusion.py
.venv/bin/python scripts/run_reviewer_analyses.py
.venv/bin/python scripts/run_synthetic_sweep.py
# 7. regenerate all sixteen paper figures
PYTHONPATH=. .venv/bin/python scripts/make_paper_figures.py
# 8. re-verify every bibliography record against Crossref / arXiv / source URL
.venv/bin/python ../code/scripts/verify_bibliography.py ../kprs_reference.bib \
    --json results/bibliography_verification.json \
    --markdown results/bibliography_verification.md
```

Figures are authored at the paper's true text width (5.50 in) or half of it and are
included with `width=\linewidth`, so nothing is rescaled at include time and a 7 pt
label in a figure is a 7 pt label on the page.

## Tests

```bash
.venv/bin/python -m pytest tests/ -q
```

From the repository root, the release audit also checks the result artifacts,
bibliography report, abstract constraint, figures, LaTeX overflow log, page marker,
and (when a Lean executable is supplied) the formal file:

```bash
PYTHONPATH=code code/.venv/bin/python code/scripts/check_release.py \
  --lean /path/to/lean
```

Add `--lean-build` to run `lake build` and the axiom audit as well; that needs a
Mathlib checkout wired into `formal/.lake/packages`.

Use `--compile` to rebuild the main paper and standalone supplement with Tectonic.
Exact package versions from the audited environment are in
`requirements-core.txt`; encoder-only dependencies are separated in
`requirements-encoders.txt`. See `DATA_MANIFEST.md` for excluded large assets.

## Data provenance

- GDSCv2/GDSC1 fitted dose response (Sanger, release 8.5, 27Oct23)
- screened compounds (Sanger, release 8.5)
- DepMap 24Q2 `Model.csv` + `OmicsExpressionProteinCodingGenesTPMLogp1.csv`
- L1000 landmark genes (GEO GSE92742 gene info)
- scGPT whole-human checkpoint (bowang-lab/scGPT, Google Drive)
- ChemBERTa-2 (seyonec/ChemBERTa-zinc-base-v1, HuggingFace)
