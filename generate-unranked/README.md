# Generate unranked levels

Sample new Mario levels from one saved model checkpoint. On macOS or Linux,
run the command below from the project root using its `.venv`. The script uses
the checkpoint’s channel codebook, the model definitions in `model-training/concat-latent-space/`,
and the sprite assets in
`datasets/fun-study-dataset-analysis/Mario-Fun-Study/smb/assets/`.
For Python environment setup, see the [training guide](../model-training/concat-latent-space/TRAINING.md).

```bash
.venv/bin/python generate-unranked/generate_unranked.py \
  --checkpoint model-training/concat-latent-space/runs-staged-kl/initial_model_architecture_softmax_weighted_staged_fixed_kl_target/3e-4_1e-1_1e-4_1e-2_3/checkpoints/epoch_085.pt \
  --count 5
```

| Argument | Meaning |
| --- | --- |
| `--checkpoint PATH` | Required path to one model checkpoint. Use an absolute path or one relative to your current directory. |
| `--count N` | Required positive number of levels to generate. |
| `--output-name NAME` | Optional folder path relative to `results/`, such as `rank-net/m3_sw_e33`. |
| `--device DEVICE` | Optional. Choose `cpu`, `cuda`, `mps`, or `auto`. The default, `auto`, selects the first available device in the order CUDA, MPS, CPU. |

## Output

Add `--output-name "epoch-085 samples"` to save levels in
`generate-unranked/results/epoch-085 samples/`. By default, the folder is
`generate-unranked/results/<checkpoint-stem>-<path-hash>/`. The 12-character
hash comes from the checkpoint’s resolved path, using a project-relative path
for checkpoints inside the project. This distinguishes checkpoints from
different runs that share a filename such as `epoch_085.pt`.

The command prints the output directory. A successful rerun with the same
checkpoint and output folder replaces the previous results, including when you
request fewer levels.

| File | Contents |
| --- | --- |
| `01_generated.png` | Rendered first sample. |
| `01_generated.npy` | First sample’s binary level encoding. |
| `01_latent.npy` | Latent vector used for the first sample. |
| `channels.json` | Channel codebook from the checkpoint. |
| `samples.json` | Checkpoint, seed, sample count, and per-sample filenames. |

The remaining samples are numbered `02`, `03`, and so on in sampling order.
The manifest’s `comparison_image` field is `null`.

See [EXPLAIN.md](EXPLAIN.md) for the sampling and decoding steps.
