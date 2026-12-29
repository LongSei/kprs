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
| Interaction fusion head | 0.4006 | [0.3364, 0.4648] |

Both heads lose on 65 of 81 drugs, at p = 1.5e-10 and p = 3.0e-6 by a paired
Wilcoxon. The fusion head's interval overlaps the prior's, so the paired test
is what licenses the claim, not the intervals. The two ridge target forms
differ by 0.0001, so the failure is not an artefact of target scaling.

Neither head fails by looking in the wrong place. Across all 81 drugs each
head's per-drug correlation rises with the prior's own (rho = 0.90 and 0.91),
so neither finds structure the prior misses. They differ in how they fall
short, and reading that off the raw regression would be wrong: regressing head
on prior attenuates toward zero because the prior is itself a per-drug
estimate. Dividing by its reliability, which 400 random half-splits of the cell
lines put at 0.864 after Spearman-Brown:

| | raw slope | corrected | below 1 |
| --- | --- | --- | --- |
| Ridge head | 0.587 +/- 0.033 | **0.680 +/- 0.038** | 8.4 SE |
| Fusion head | 0.860 +/- 0.042 | **0.995 +/- 0.049** | 0.1 SE |

So the ridge head really does fall further behind the easier a drug is, and by
quartile of the prior's own score it wins on 0.55, 0.25, 0.00, 0.00 of drugs.
The fusion head does not: corrected, its slope is indistinguishable from one,
so it tracks the prior across the whole range and sits below it by a roughly
constant margin. Uniformly worse, not progressively worse. The ratio of the two
slopes, 1.46, is unchanged by the correction, because a common attenuation
factor cancels when both are regressed on the same prior.

Both readings are robust to R, in opposite directions, which is worth checking
because the distance below one is `(R - b)/se` and so moves linearly with R. The
reliability's own 95% interval across drugs is [0.788, 0.913]. Over it the ridge
head stays between 6.1 and 9.9 standard errors below one, reaching two only at
R = 0.653; the fusion head runs from 1.7 standard errors above one to 1.3 below
it, reaching two only at R = 0.944. Both thresholds stay outside even a 99.9%
interval, so neither conclusion turns on where R sits. They are not equally
secure, though: in standard errors of R itself (0.031 by the delta method) the
ridge threshold clears its arm by 4.3 and the fusion threshold by 1.0, so the
compression result is the better bounded of the two.

`data/results/almanac_attenuation.json` holds that check and the sweep. Two
things about it are corrections to earlier versions of this file. It once
claimed both slopes were below one at 12.5 and 3.3 standard errors, from the
uncorrected regression; and it then said the fusion head's compression was
*entirely* measurement error, which overshoots -- at the top of R's range about
1.3 standard errors of compression remain, short of significance but not
nothing. The defensible statement is that the fusion slope is consistent with
one across the plausible range, not that the effect is absent.

`data/results/almanac_margin_test.json` holds that test, and it is worth saying
what it replaced. An earlier reading of this screen said the heads overtake the
prior only where it has almost no signal, from 8 drugs picked out after seeing
which ones won, against their own 73-drug complement. Retested over all 81
drugs with no subgroup, the margin declines no faster than the arithmetic of
comparing head minus prior against prior already forces: the observed
coefficient sits inside a 20,000-draw permutation null. The quartile pattern
above is the slope, not competence on hard drugs, and the earlier sentence was
withdrawn.

In the fusion run 11 of 81 folds stopped at the epoch ceiling rather than
converging, so 0.4006 is a floor. That run reuses the same frozen scGPT rows, so it varies the screen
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
