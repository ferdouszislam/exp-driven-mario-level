# A, A-prime, and B expressive range

Run from the repository root using the project Python environment.

```bash
.venv/bin/python evaluation/player-exp-era-a-v-aprime-v-b/evaluate.py \
  generate-ranked/results/three-level-collections/m0_softmax_wpenalty_e92/test_set \
  --output-name m0_softmax_wpenalty_e92/test_set
```

Pass one ranked `three-level-collections` split. Each successful comparison
contributes `A.npy` (the preferred source level), `A_prime_generated.npy`
(the generated level), and `B.npy` (the less-preferred reference level).
Repeated source levels count once per comparison. A and B use recorded path
masks, and A-prime uses its predicted path mask.
[Ranked generation guide](../../generate-ranked/README.md)

The example writes to this module's `results/m0_softmax_wpenalty_e92/test_set/`.
Use `--output-name` to choose a relative folder under `results/`. The default
is `results/<input-folder-name>-<path-hash>/`.

- `linearity_leniency.png` plots linearity against leniency.
- `player_y_mean_std.png` plots mean player y-position against its population
  standard deviation.
- `pair_metrics.csv` records all three encoding paths and four metrics per
  level for each comparison. Undefined values appear as blank cells.
- `summary.json` records input provenance, successful comparison and generation
  failure counts, and plotted and omitted level counts for each panel.

Both plots show three side-by-side panels in A, A-prime, B order. The panels
share axes, a 20-by-20 bin grid spanning the pooled values, and a color scale
showing the number of levels per bin. A level appears in a plot when both of
its plotted metrics are defined.
[Metric definitions](../player-exp-era-a-v-aprime/EXPLAIN.md)
