# Linearity and leniency expressive range

Run the evaluator from the repository root with the project's Python environment.
It uses the root requirements, including NumPy, Pillow for the shared level
decoder, and Matplotlib.

```bash
.venv/bin/python evaluation/diversity-era-linearity-leniency/evaluate.py \
  'model-training/concat-latent-space/runs-staged-kl/initial_model_architecture_softmax_weighted_staged_fixed_kl_target/3e-4_1e-1_1e-4_1e-2_3/reconstructions/generated/epoch_085'
```

Pass one or more generated epoch or split folders. Each folder supplies its own
`channels.json` codebook and generated level arrays such as `01_generated.npy`.
Multiple folders are pooled into one CSV and one ERA plot. For example, combine
a model's test and validation levels with this command.

```bash
.venv/bin/python evaluation/diversity-era-linearity-leniency/evaluate.py \
  generate-ranked/results/generated-levels/m0_softmax_wpenalty_e92/test_set \
  generate-ranked/results/generated-levels/m0_softmax_wpenalty_e92/validation_set \
  --output-name m0_softmax_wpenalty_e92/generated-ranked/test_and_validation
```

Pass a folder path relative to this evaluator's `results/` with `--output-name`.
For example, `--output-name experiments/epoch_085` saves to
`results/experiments/epoch_085/`. By default, results go to
`results/<input-folder-name>-<path-hash>/` for one folder and
`results/combined-<path-hash>/` for multiple folders. The 12-character hash
comes from the resolved input paths, using project-relative paths for folders
inside the project. Changing the order of the same folders keeps the same
default destination.

- **`linearity_leniency.csv`** has one row per sample. It includes the epoch folder,
  the sample path relative to the input directory, both scores, and the component
  counts. In a combined CSV the `input_folder` column identifies the source of
  each sample. `linearity_status=insufficient_terrain` and a blank `linearity`
  cell indicate that fewer than three columns had terrain.
- **`linearity_leniency.png`** plots defined linearity against raw leniency. It
  uses a scatter plot for up to 50 plottable samples and a 2D histogram for
  more than 50 plottable samples. The title shows the input label and how many
  samples had undefined linearity.

By default, the PNG scales to its own samples. To compare runs with shared
axes, pass the same bounds to each run, in linearity-minimum, linearity-maximum,
leniency-minimum, leniency-maximum order. For example, append
`--plot-range -1.5 0 -35 0` to the command. Histograms also share their
20-by-20 bins when the bounds match. The evaluator reports an error if the
chosen bounds would omit any plottable sample.

See [EXPLAIN.md](EXPLAIN.md) for formulas, tile rules, and research sources.
