# A and A-prime expressive range

Run from the repository root using the project Python environment.

```bash
.venv/bin/python evaluation/player-exp-era-a-v-aprime/evaluate.py \
  generate-ranked/results/three-level-collections/m0_softmax_wpenalty_e92/test_set \
  --output-name m0_softmax_wpenalty_e92/test_set
```

Pass one ranked `three-level-collections` split containing `samples.json`, its
shared channel codebook, and the comparison folders. Each successful comparison
contributes its `A.npy` and `A_prime_generated.npy`. A preferred level that occurs
in several comparisons contributes once per comparison.
[Ranked generation guide](../../generate-ranked/README.md)

The example writes to this module's `results/m0_softmax_wpenalty_e92/test_set/`.
Use `--output-name` to choose a relative folder under `results/`. The default is
`results/<input-folder-name>-<path-hash>/`, where the 12-character hash is
derived from the resolved input path. Paths inside the repository are hashed
relative to its root.

- `linearity_leniency.png` shows linearity against leniency for A and A-prime.
- `player_y_mean_std.png` shows mean player y-position against its population
  standard deviation for A and A-prime.
- `pair_metrics.csv` records both paths and all four metric values per side
  for each comparison. Undefined values appear as blank cells.
- `summary.json` records the input split, checkpoint, pair and generation
  failure counts, and the number of levels included in each plot.

See [how to read the plots](EXPLAIN.md) for the metric definitions and counting rules.
