# K-PRS: what a frozen single-cell foundation model is worth for cold-start drug response

Code and recorded results for *"A Frozen Single-Cell Foundation Model
Contributes Nothing to Cold-Start Drug Response: A Matched-Control Study"*,
under review at the KDD 2027 AI for Sciences track.

This is a measurement, and the measurement is negative. Given a drug the model
has never seen, a frozen scGPT embedding of a cell line buys nothing over
inputs that cost almost nothing to obtain. The paper reports that; this
repository is how it was obtained.

## The result in one table

Strict leave-one-drug-out on GDSCv2, mean per-drug Pearson, from
`data/results/baselines_full.json`. Every row is the same protocol and the same
split, so the rows are comparable to each other:

| Method | Mean per-drug PCC |
| --- | --- |
| K-PRS, the zero-training kernel estimator | 0.6543 |
| Per-cell-line mean, which reads no drug at all | 0.6442 |
| Kernel ridge | 0.6383 |
| Drug k-NN | 0.5879 |
| Ridge head trained on response labels | 0.1480 |
| Interaction fusion head trained on response labels | 0.0520 |

Two things in that table carry the paper. The estimator beats a baseline that
ignores the drug entirely by about a point of correlation. The heads that are
trained on the labels do far worse than either, which is the cold-start failure
the paper is about rather than a tuning accident: their penalties and
architectures are chosen inside each fold, and residualising the target moves
them very little.

Numbers from other files in `data/results/` are **not** interchangeable with
these. The headline in `main_result_full.json` (0.7085) comes from a different
configuration, and the paper states which protocol each number belongs to.
Quoting one against the other would compare two different experiments.

## An independent screen

`data/results/almanac.json` repeats the central comparison on NCI-ALMANAC: a
different laboratory, a different panel, percent growth rather than a fitted
log IC50, and 65 of its 81 usable compounds absent from GDSCv2.

| Method | Mean per-drug PCC | 95% CI |
| --- | --- | --- |
| Per-cell-line mean | 0.4652 | [0.3954, 0.5308] |
| Ridge head, raw target | 0.3086 | [0.2633, 0.3513] |
| Ridge head, residual target | 0.3085 | [0.2631, 0.3512] |

The head loses on 65 of 81 drugs, p = 1.5e-10 by a paired Wilcoxon. The two
target forms differ by 0.0001, so the failure is not an artefact of target
scaling. That run reuses the same frozen scGPT rows, so it varies the screen
and not the cell representation.

## What is here, and what is not

```
software/code/        the library, the pipelines and the tests
software/code/kprs/   kernels, the estimator, baselines, metrics, explanations
data/results/         every recorded result the paper cites, as JSON and npy
```

Not included, deliberately:

- **The paper itself.** It is under review.
- **Raw and processed data.** GDSC and NCI-ALMANAC are redistributed by their
  own projects under their own terms. `software/code/DATA_MANIFEST.md` and
  `scripts/build_gdsc2.py` say what to download and how it was processed.
- **Encoder checkpoints and embeddings.** scGPT and ChemBERTa-2 come from their
  authors. The scripts that produce the frozen embeddings are included; the
  multi-gigabyte outputs are not.
- **The Lean development.** `software/code/README.md` describes a `formal/`
  directory that is part of the full project and outside the scope released
  here, so paths to it in that file will not resolve in this repository.

## Reproducing

`software/code/README.md` has the full pipeline. The short version is that the
frozen embeddings are built once, and then every evaluation runs against the
same recorded matrices, so a claim in the paper maps to a file in
`data/results/`.

The ALMANAC replication needs only numpy and torch once its features are
prepared:

```bash
python scripts/run_almanac_fusion.py --features    # needs rdkit, run once
python scripts/run_almanac_fusion.py --shard 0/16  # repeat per shard
python scripts/run_almanac_fusion.py --merge       # refuses an incomplete set
```

The merge validates every fold rather than every file. A shard that writes a
column of nulls would once have passed as present and been scored; it is now
refused, and `software/code/tests/test_almanac_merge.py` makes that fail on
purpose five ways.

## Licence

None yet. Until a licence file is added, default copyright applies and this
code is readable but not reusable. If you want to build on it, open an issue
and ask.
