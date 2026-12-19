# RankNet CNN-VAE preference training

These six pipelines use the encoder, decoder, weighted reconstruction objective, and schedules of the corresponding [M3](../concat-latent-space/model_arch_3.md) and [M4](../concat-latent-space/model_arch_4.md) pipelines. Each has its own `model.py`, `train.py`, and editable `hyperparameter-combinations.txt`.

## Pairwise FC tail

Each sampled latent vector has 32 features. The same FC tail scores each vector independently.

| Layer | M3 | M4 |
|---|---|---|
| Linear 32 → 64 | ReLU | ReLU, dropout 0.2 |
| Linear 64 → 32 | ReLU | ReLU, dropout 0.2 |
| Linear 32 → 1 | Linear score | Linear score |

For playthroughs A and B, let `s_A = score_latent(z_A)` and `s_B = score_latent(z_B)`. The model returns `d = s_A - s_B` as its pairwise preference logit. The predicted probability that A is preferred to B is `sigmoid(d)`. For example, scores of 2 and 0.5 give a difference of 1.5 and a probability of approximately 0.818.

The target is 1 when A is preferred to B and 0 for the reverse order. Ranking loss uses `binary_cross_entropy_with_logits(d, target)`, which includes the sigmoid. Both input orders remain in training. Evaluation disables dropout and reuses the same sampled latents for both orders, so reversing a fixed pair negates the preference logit.

The total training loss combines the weighted reconstruction loss, KL divergence, and ranking BCE using the corresponding lambda weights. During VAE-only epochs the ranking tail is skipped.

| Component | Trainable parameters |
|---|---:|
| Shared encoder | 626,912 |
| Shared decoder | 484,406 |
| Shared scoring tail | 4,225 |
| **Total** | **1,115,543** |

## Training pipelines

| Pipeline | Default epochs | Schedule |
|---|---:|---|
| [M3 joint](model_arch_3_softmax_weighted/) | 100 | Joint throughout |
| [M3 staged fixed KL](model_arch_3_softmax_weighted_staged_fixed_kl/) | 150 | 75 VAE-only, 75 joint, fixed KL |
| [M3 staged linear KL](model_arch_3_softmax_weighted_staged_linear_kl/) | 150 | 75 VAE-only, 75 joint, KL warm-up to epoch 50 |
| [M4 joint](model_arch_4_softmax_weighted/) | 100 | Joint throughout |
| [M4 staged fixed KL](model_arch_4_softmax_weighted_staged_fixed_kl/) | 150 | 75 VAE-only, 75 joint, fixed KL |
| [M4 staged linear KL](model_arch_4_softmax_weighted_staged_linear_kl/) | 150 | 75 VAE-only, 75 joint, KL warm-up to epoch 50 |

Use the [shared Python environment](../../requirements.txt) at the repository root. Fill in each chosen pipeline's hyperparameter file with one complete combination per row, using the original five-column order.

```text
# learning_rate, lambda_rec, lambda_kl, lambda_rank, background_error_weight
```

From the repository root, run the chosen trainer. For example, the M3 joint trainer with a final-epoch checkpoint is:

```bash
.venv/bin/python model-training/rank-net/model_arch_3_softmax_weighted/train.py \
  --checkpoint-start-epoch 100 --checkpoint-end-epoch 100
```

Use the same trainer options described in the [training guide](../concat-latent-space/TRAINING.md). Runs default to `runs/` within the chosen pipeline directory.

## Analyze runs and use checkpoints

From the repository root, use the shared [analysis](../ANALYZE_RUNS.md) and [generation](../RECONSTRUCTION_AND_GENERATION.md) scripts with the RankNet run directory:

```bash
.venv/bin/python model-training/analyze_runs.py \
  --runs-dir model-training/rank-net/model_arch_3_softmax_weighted/runs

.venv/bin/python model-training/generate_levels.py \
  --runs-dir model-training/rank-net/model_arch_3_softmax_weighted/runs
```

The [unranked generator](../../generate-unranked/README.md), [ranked generator](../../generate-ranked/README.md), [accuracy and F1 evaluator](../../evaluation/accuracy-f1/README.md), and [CNN evaluator](../../evaluation/cnn-observe/README.md) accept RankNet checkpoints through their existing checkpoint arguments.
