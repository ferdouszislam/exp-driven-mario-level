# M0 weighted softmax with linear KL warm-up

This pipeline uses the architecture and weighted reconstruction objective from [`initial_model_architecture_softmax_weighted`](../initial_model_architecture_softmax_weighted/README.md).

The first half of `--epochs`, rounded down, trains the VAE. The remaining epochs train the VAE and FC tail jointly. The default budget is 150 epochs, with joint training starting at epoch 76. The minimum budget is two epochs.

The first third of the VAE-only phase, rounded up, warms up KL linearly. At the default budget, the KL weight rises from zero in epoch 1 to the row's `lambda_kl` in epoch 25 and stays there through epoch 150. When the warm-up lasts one epoch, the target starts in epoch 2.

Edit `hyperparameter-combinations.txt` in this folder to choose runs. Each row has five values in this order.

```text
learning_rate, lambda_rec, lambda_kl, lambda_rank, background_error_weight
```

After the shared setup in [TRAINING.md](../TRAINING.md), run from the repository root.

```bash
cd model-training/concat-latent-space/initial_model_architecture_softmax_weighted_staged_linear_kl
../../../.venv/bin/python train.py --epochs 150 \
  --checkpoint-start-epoch 75 150 --checkpoint-end-epoch 75 150
```

This command saves a checkpoint at the end of each phase. Outputs default to `runs/<UTC-timestamp>/` in this folder. See the [staged training guide](../TRAINING.md#staged-training-for-weighted-m0-and-m2) for the other variations and how to interpret saved metrics.
