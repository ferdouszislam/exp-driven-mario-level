# Rank saved experiment epochs

The shared [analyze_runs.py](analyze_runs.py) works with results from any architecture. Select the results with `--runs-dir`; it reads saved metrics and configuration without importing a model. You can run it from a model folder using the shared root virtual environment. For example, from the repository root:

```bash
cd model-training/concat-latent-space/model_arch_1
../../../.venv/bin/python ../../analyze_runs.py --runs-dir runs
```

Use `model-training/concat-latent-space/initial_model_architecture` or `model-training/concat-latent-space/model_arch_2` in the `cd` command for another architecture. The equivalent command from the repository root is:

```bash
.venv/bin/python model-training/analyze_runs.py --runs-dir model-training/concat-latent-space/model_arch_1/runs
```

The script scans the selected runs folder's `<experiment-version>/<combination>/epoch_metrics.csv`
and reads each combination's saved `config.json`. It uses the original combination
number and hyperparameters from that configuration, regardless of folder sorting
or changes to `hyperparameter-combinations.txt`. No model loading or retraining is needed.
The only extra dependency beyond Python's standard library is Matplotlib, already
listed in the repository-root [requirements.txt](../requirements.txt).

The same commands work inside any of the six `_weighted` pipeline folders. Their saved `background_error_weight` is retained as an additional column in ranking CSVs and displayed in chart titles. Existing four-hyperparameter runs remain supported; if a report contains both kinds, that column is blank for runs without the conditional penalty. Reconstruction components already include their saved background-error penalty and exclude the outer lambda weights. Compare their values with the reconstruction objective and multiplier in view.

For **each experiment version separately**, it selects:

1. The 10 highest validation accuracies, breaking ties by the smaller absolute
   difference between train and validation accuracy.
2. The 10 smallest absolute train/validation accuracy differences, breaking ties
   by higher validation accuracy.

By default, only epochs with **train accuracy > 0.8 and validation accuracy > 0.5**
are candidates for either ranking. Set separate cutoffs with `--min-train-accuracy`
and `--min-validation-accuracy`; both accept finite values between 0 and 1.
An epoch is excluded if either accuracy is equal to or below its cutoff.
Optionally require minimum KL divergence with `--min-train-kl-divergence` and
`--min-validation-kl-divergence`. Each accepts a finite nonnegative value with no
upper bound and requires the corresponding saved KL divergence to be **strictly
greater** than that value. Either option can be used independently; omitted KL
cutoffs apply no filter, so zero KL remains eligible when accuracy requirements
are met. These cutoffs use the unweighted KL values saved in `epoch_metrics.csv`,
and all enabled accuracy and KL requirements must be met for either ranking.
Both report indexes show the active cutoffs and eligible epoch counts.
**Multiple epochs from one combination are allowed.**
If both requested ranking keys tie, lower combination number wins, then earlier epoch.
If fewer than 10 eligible rows exist, all eligible rows are returned. If none qualify,
the CSVs contain headers only, the report states that no epochs qualify, and no PNGs
are selected for that experiment.
The difference is computed using decimal arithmetic on the logged accuracy values;
ranking does not use rounded display values or a tie tolerance.

## Outputs

By default, reports are saved to `run-analysis/` beside the selected runs folder:

```text
run-analysis/
  README.md
  <experiment-version>/
    README.md
    top_validation_accuracy.csv
    smallest_accuracy_gap.csv
    plots/
      combination_01_epoch_023.png
      ...
```

Each CSV contains the rank, experiment and architecture names, original combination
number/ID and folder, learning rate, all three loss weights, batch size, latent
dimension, dropout, seeds, epoch, absolute accuracy gap, and the train/validation
values for total loss, reconstruction loss, KL divergence, ranking BCE, accuracy,
and normalized tile Hamming distance. Original pipelines use `reconstruction_bce`;
the `_softmax` variants use `reconstruction_loss` = mean tile cross-entropy + mean
path BCE. Their `tile_cross_entropy` and `path_bce` component columns are retained
when present. F1 scores are also retained when present.
Source CSV/config paths and a PNG path make each result traceable. Source paths are
relative to the input runs folder; PNG paths are relative to the experiment report.
Logged metric strings are preserved in the CSVs without rounding.

Each unique selected `(experiment version, combination, epoch)` gets **one PNG with
six bar-chart panels**, with a Train and Validation bar in every panel. If an epoch
appears in both lists, both entries link to the same PNG. Total loss is already
weighted; reconstruction, KL, and ranking losses exclude the outer lambda weights, exactly as
saved by training. The reconstruction panel is labeled for the saved loss convention.
Accuracy and Hamming distance use the original 0–1 scale. Chart labels and Markdown
previews display six significant digits; CSVs contain the full logged values.

Rerunning overwrites matching report/PNG files. After refreshing an experiment's
reports, earlier PNGs named `combination_<number>_epoch_<number>.png` that are no
longer selected are removed from its `plots` directory. Other files are retained.
Use a different `--output-dir` to keep separate snapshots. Input run files are read only.
Malformed inputs, missing required metrics/configurations, non-finite values, and
duplicate combination numbers or epochs produce an error before report generation.
Folders with no `*/epoch_metrics.csv` are not discovered automatically; requesting
one explicitly with `--experiment` reports an error.

## Options

The following commands run **inside your chosen architecture folder**:

```bash
# Analyze just one version.
../../../.venv/bin/python ../../analyze_runs.py --runs-dir runs --experiment m2_e100_v3

# Set separate strict minimum accuracies (defaults: train > 0.8, validation > 0.5).
../../../.venv/bin/python ../../analyze_runs.py --runs-dir runs \
  --min-train-accuracy 0.9 --min-validation-accuracy 0.6

# Also require train KL > 0.01 and validation KL > 0.02 (defaults: no KL cutoffs).
../../../.venv/bin/python ../../analyze_runs.py --runs-dir runs \
  --min-train-kl-divergence 0.01 --min-validation-kl-divergence 0.02

# Analyze selected versions and keep a separate report snapshot.
../../../.venv/bin/python ../../analyze_runs.py --runs-dir runs \
  --experiment m1_e50 --experiment m2_e100_v2 \
  --top-n 5 --output-dir /tmp/mario-top-five

# Analyze another runs folder (paths may be relative or absolute).
../../../.venv/bin/python ../../analyze_runs.py \
  --runs-dir /path/to/runs --output-dir /path/to/reports
```

When `--output-dir` is omitted, `run-analysis` is created beside the selected runs
folder. If `--runs-dir` is omitted, the script uses the
`model-training/concat-latent-space/runs/` folder, resolved relative to the script. Explicit relative
paths resolve from your current directory. Output must be outside the input runs directory.

From a concatenated-latent model folder, analyze its family's shared runs folder explicitly with:

```bash
../../../.venv/bin/python ../../analyze_runs.py --runs-dir ../runs
```

This writes reports to `model-training/concat-latent-space/run-analysis/` by default, beside the selected earlier runs folder. An explicit `--output-dir` chooses another location.

To analyze the shared runs folder of either training family from the repository root, use:

```bash
.venv/bin/python model-training/analyze_runs.py \
  --runs-dir model-training/concat-latent-space/runs

.venv/bin/python model-training/analyze_runs.py \
  --runs-dir model-training/rank-net/runs
```

From inside `model-training/`, the equivalent commands are:

```bash
../.venv/bin/python analyze_runs.py --runs-dir concat-latent-space/runs
../.venv/bin/python analyze_runs.py --runs-dir rank-net/runs
```

Run the focused checks **from the repository root** with:

```bash
.venv/bin/python -m unittest discover -s model-training/concat-latent-space/tests -p 'test_analyze_runs.py'
```
