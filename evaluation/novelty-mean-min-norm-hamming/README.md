# Novelty by mean minimum normalized Hamming distance

Run from the repository root using the [project Python environment](../../requirements.txt).
Pass one generated levels folder containing `*_generated.npy` arrays and `channels.json`.
When present, `samples.json` identifies which arrays and codebook to use.

```bash
.venv/bin/python evaluation/novelty-mean-min-norm-hamming/evaluate.py \
  path/to/generated/epoch_085 \
  --output-name experiments/epoch_085
```

`--output-name` takes a folder path relative to this evaluator's `results/`.
The example saves to `results/experiments/epoch_085/`. By default, results go to
`results/<input-folder-name>-<path-hash>/`. The 12-character hash comes from the
resolved input path, using a project-relative path for folders inside the
project.

When the generated folder can be linked to a saved training run, the evaluator
uses that run's fitting comparisons from `split.json`. Use
`--training-run path/to/run` to supply the run folder explicitly after moving
generated files. If no run is available, the evaluator uses all comparisons in
the preprocessed dataset's `train_set`. It uses the run's recorded dataset
location when available and the repository's standard preprocessed export by
default. Use `--dataset` to point to a different location for the export.

- `novelty.csv` records each generated sample's nearest training encoding, tile
  mismatch count, and normalized distance. Training encoding paths are relative
  to the preprocessed dataset.
- `summary.json` records the input and training reference, both level counts,
  and `overall.mean_min_normalized_hamming_distance` on a 0–1 scale.

See [EXPLAIN.md](EXPLAIN.md) for the calculation.

## Compare train, validation, and test scores

From the repository root, run the chart script with the project Python environment.

```bash
.venv/bin/python evaluation/novelty-mean-min-norm-hamming/train-val-test-analysis.py
```

The script takes no arguments. It recursively searches `results/` and reads
the saved mean minimum normalized Hamming distance from `summary.json` in
each of `train_set/`, `validation_set/`, and `test_set/`. These folders can be
directly under the model folder or inside its `generated-ranked/` folder.
Each model with all three splits gets a bar chart on the 0–1 novelty scale in
its model folder, for example `results/rank-net/<model-name>/train-val-test-analysis.png`.
The dashed reference line marks the flat level with two ground rows and 14 empty
rows. Its novelty against the default training set is `116 / 2816 ≈ 0.041193`.
