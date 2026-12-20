# Fun preference accuracy and F1

Run from the repository root with the [project Python environment](../../requirements.txt).
Pass the path to one saved model checkpoint.

```bash
.venv/bin/python evaluation/accuracy-f1/evaluate.py \
  path/to/checkpoints/epoch_085.pt
```

Train and validation use the checkpoint's recorded fitting and validation
comparisons. For a capped run, the train score covers the comparisons used for
fitting. Test uses every comparison in the preprocessed export's `test_set`.
If an older checkpoint has no validation comparisons, its validation result is
reported as `null`.

The evaluator uses the checkpoint's dataset location when available and the
repository's preprocessed export as a fallback. Pass
`--dataset path/to/preprocessed_dataset` to select a relocated export.
Use `--device cpu`, `--device cuda`, or `--device mps` to select a device.
By default it uses CUDA, then MPS, then CPU in order of availability.

The CLI prints accuracy and F1 for each split. It writes `summary.json` with
the checkpoint and dataset paths, scores on a 0–1 scale, comparison counts, and
confusion matrices. The file goes in `results/<checkpoint-stem>-<path-hash>/`
under this evaluator. The 12-character hash uses the resolved checkpoint path,
relative to the project for checkpoints inside it. Pass a folder path relative
to `results/` with `--output-name`. For example, `--output-name experiments/epoch_085`
saves to `results/experiments/epoch_085/`.

See [EXPLAIN.md](EXPLAIN.md) for the scoring method.

## Compare train, validation, and test scores

From the repository root, run the chart script with the project Python environment.

```bash
.venv/bin/python evaluation/accuracy-f1/train-val-test-analysis.py
```

The script takes no arguments. It recursively searches `results/` for model
folders containing a `summary.json` with accuracy and F1 for all three splits.
It also accepts a `summary.json` for each split in `train_set/`,
`validation_set/`, and `test_set/` under the model folder. Each model with all
three splits gets a grouped bar chart in its own folder, for example
`results/rank-net/<model-name>/train-val-test-analysis.png`.
