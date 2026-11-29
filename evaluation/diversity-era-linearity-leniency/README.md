# Linearity and leniency expressive range

Run the evaluator from the repository root with the project's Python environment.
It uses the root requirements, including NumPy, Pillow for the shared level
decoder, and Matplotlib.

```bash
.venv/bin/python evaluation/diversity-era-linearity-leniency/evaluate.py \
  'model-training/runs-staged-kl/initial_model_architecture_softmax_weighted_staged_fixed_kl_target/3e-4_1e-1_1e-4_1e-2_3/reconstructions/generated/epoch_085'
```

Pass one epoch folder such as `generated/epoch_085`. It supplies the
`channels.json` codebook and generated level arrays such as `01_generated.npy`.

Pass a folder path relative to this evaluator's `results/` with `--output-name`.
For example, `--output-name experiments/epoch_085` saves to
`results/experiments/epoch_085/`. By default, results go to
`results/<input-folder-name>-<path-hash>/`. The 12-character hash comes from the
resolved input path, using a project-relative path for folders inside the
project.

- **`linearity_leniency.csv`** has one row per sample. It includes the epoch folder,
  the sample path relative to the input directory, both scores, and the component
  counts. `linearity_status=insufficient_terrain` and a blank `linearity` cell
  indicate that fewer than three columns had terrain.
- **`linearity_leniency.png`** plots defined linearity against raw leniency. It
  uses a scatter plot for up to 50 plottable samples and a 2D histogram for
  an epoch with more than 50 plottable samples. The title shows the epoch
  name and how many samples had undefined linearity.

By default, the PNG scales to its own samples. To compare runs with shared
axes, pass the same bounds to each run, in linearity-minimum, linearity-maximum,
leniency-minimum, leniency-maximum order. For example, append
`--plot-range -1.5 0 -35 0` to the command. Histograms also share their
20-by-20 bins when the bounds match. The evaluator reports an error if the
chosen bounds would omit any plottable sample.

See [EXPLAIN.md](EXPLAIN.md) for formulas, tile rules, and research sources.
