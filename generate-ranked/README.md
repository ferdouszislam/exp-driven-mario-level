# Generate ranked levels

Generate one Mario level `A'` for each preferred-first comparison `A > B`
using a saved CNN-VAE checkpoint. The script uses the original level `B`
as the ranking reference and saves a comparison image of `A`, `B`, and `A'`.
Run from the project root using its `.venv`.
[Training and environment setup](../model-training/concat-latent-space/TRAINING.md)

```bash
.venv/bin/python generate-ranked/generate_ranked.py \
  --checkpoint selected-models/m0_softmax_wpenalty_e92.pt \
  --source-level-path datasets/fun-study-dataset-analysis/preprocessed_dataset \
  --output-name m0-e92
```

A dataset root processes the `train_set`, `validation_set`, and `test_set`
directories it contains. Pass a specific split directory to process it by
itself. Repeat `--source-level-path` to supply several directories with
distinct folder names. Each split directory contains one subdirectory per
pair with a `ranking.txt` listing the preferred and less-preferred level IDs
on successive lines and a `<level-id>.npy` for each ID. The binary arrays
use the checkpoint’s tile and path channel order.

## Arguments

Use one checkpoint selection option, either `--checkpoint`,
`--checkpoints-dir`, or `--runs-dir`.

| Argument | Meaning |
| --- | --- |
| `--checkpoint PATH` | Model checkpoint. Repeat to process several checkpoints. |
| `--checkpoints-dir DIR` | Process the `.pt` files directly in one directory. |
| `--runs-dir DIR` | Recursively find `.pt` files in `checkpoints` directories under this root. |
| `--source-level-path PATH` | Dataset root or split directory. Repeatable. Also accepts `--source` or `--dataset`. Defaults to the repository’s preprocessed dataset. |
| `--n-latent N` | Positive number of prior samples per search batch. Default `100`. Alias `--n_latent`. |
| `--threshold P` | The starting latent’s score must be strictly greater than `P`, which must be in `[0, 1)`. Default `0.5`. Alias `--rank-threshold`. |
| `--learning-rate RATE` | Positive fixed Adam learning rate. Default `3e-4`. Alias `--lr`. |
| `--radius R` | Maximum L2 distance from the starting latent. Default `0.5`. Use `0` to hold that latent fixed. Alias `--r`. |
| `--steps N` | Number of Adam updates per pair. Default `100`. Use `0` to decode the accepted draw directly. |
| `--max-batches N` | Maximum number of prior search batches per pair. Default `1000`, or up to 100,000 draws at the default batch size. |
| `--seed SEED` | Override the checkpoint’s saved base seed for latent sampling. Use an integer between `0` and `2**32 - 1`. |
| `--device DEVICE` | `auto`, `cpu`, `cuda`, or `mps`. Default `auto` prefers CUDA, then MPS, then CPU. |
| `--cpu-threads N` | PyTorch CPU thread count. Default `4`. |
| `--output-dir DIR` | Results root. Default `generate-ranked/results/`. |
| `--output-name NAME` | Set the checkpoint folder path relative to both output directories, such as `rank-net/m3_sw_e33`. Requires a single checkpoint. |

If no candidate exceeds the threshold within the cap, the script reports
the pair and the highest score found, then continues with the next pair.
After processing all requested splits and checkpoints, it prints how many
ranked levels failed at the cap and exits with status 1 if any did.

## Output

The output root is `generate-ranked/results/` by default. Both output
directories use `<checkpoint-stem>-<path-hash>` as the checkpoint folder
name unless you pass `--output-name`. The path hash distinguishes checkpoints
with the same filename in different directories. Both sets of files for a
split are published together after all its pairs have been attempted. A
completed split replaces earlier results for the same checkpoint and source.

### Three-level collections

`three-level-collections/<checkpoint-name>/<split>/<pair-id>/` contains
the following files for each comparison that generated a level.

| File in each pair folder | Contents |
| --- | --- |
| `A.png`, `B.png`, `A_prime.png` | Individual level renders. |
| `comparison.png` | The three labeled level renders stacked in `A`, `B`, `A'` order. |
| `A.npy`, `B.npy`, `A_prime_generated.npy` | Binary tile and path encodings. |
| `B_latent.npy` | The fixed encoder posterior sample for `B`. |
| `A_prime_initial_latent.npy`, `A_prime_latent.npy` | The accepted prior draw and the optimized latent used to generate `A'`. |
| `sample.json` | Pair identifiers, initial and final logits and scores, number of batches and draws, best step, latent displacement, and filenames. |

The parent split folder contains the checkpoint’s channel codebook in
`channels.json` and a `samples.json` manifest with the checkpoint, source,
search settings, seeds, decoding policy, and paths to the pair outputs. For
each pair that hit the cap, its folder contains a `sample.json` with the pair
IDs, failure reason, threshold, best score, and number of batches and draws.
The split manifest lists those files under `failures`.

### Generated levels

`generated-levels/<checkpoint-name>/<split>/` contains numbered files for
the final `A'` from each successful pair, such as `01_generated.png`,
`01_generated.npy`, and `01_latent.npy`. Numbering follows the pair order, so
skipped pairs leave gaps. This folder has its own `channels.json` and
`samples.json`. The manifest maps each numbered sample to its three-level
collection and records the requested, generated, and failed sample counts.

Pass one generated split folder to a level evaluator. For example, this
command evaluates the test levels from the generation command above.

```bash
.venv/bin/python evaluation/diversity-era-linearity-leniency/evaluate.py \
  generate-ranked/results/generated-levels/m0-e92/test_set
```

See [EXPLAIN.md](EXPLAIN.md) for the sampling, optimization, and projection
steps.
