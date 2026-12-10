# Paired player experience metrics

Run from the repository root using the project Python environment.

```bash
.venv/bin/python evaluation/player-exp-coeff-a-v-aprime/evaluate.py \
  generate-ranked/results/three-level-collections/m0_softmax_wpenalty_e92/test_set \
  --output-name m0_softmax_wpenalty_e92/test_set
```

Pass a ranked three-level collection split containing `samples.json`, its shared
channel codebook, and a folder per comparison. The evaluator uses the successful
entries in `samples.json` and pairs `A.npy` with `A_prime_generated.npy` in each
comparison folder. Each comparison contributes its own pair, including when
multiple comparisons use the same preferred source level.
[Ranked generation guide](../../generate-ranked/README.md)

The example writes to `results/m0_softmax_wpenalty_e92/test_set/` within this
module. `--output-name` takes a relative folder path under `results/`. The
default is `results/<input-folder-name>-<path-hash>/`, where the 12-character
hash is derived from the resolved input path. Inputs inside the repository use
their project-relative path for the hash.

- `pair_metrics.csv` records the comparison ID, both encoding paths relative to
  the input split, and linearity, leniency, player y-position mean, and player
  y-position standard deviation for both A and A-prime. Undefined level values
  have blank cells.
- `summary.json` records the input directory, checkpoint, split, pair count,
  generation failure count, and the four Pearson correlations. Each correlation
  includes its usable pair count and status.

The terminal prints each Pearson correlation. See the [metric definitions](EXPLAIN.md).

## Compare train, validation, and test scores

From the repository root, run the chart script with the project Python environment.

```bash
.venv/bin/python evaluation/player-exp-coeff-a-v-aprime/train-val-test-analysis.py
```

The script takes no arguments. It reads the saved `summary.json` files in
`train_set/`, `validation_set/`, and `test_set/` under `results/<model-name>/`.
Each model with all three splits gets a grouped bar chart at
`results/<model-name>/train-val-test-analysis.png`. The bars show the Pearson
correlations for linearity, leniency, player y-position mean, and player
y-position standard deviation. Undefined coefficients appear as `N/A`.
