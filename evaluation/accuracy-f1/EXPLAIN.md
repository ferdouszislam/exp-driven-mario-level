# How fun preference accuracy and F1 are calculated

Each comparison holds two encoded playthroughs and a strict human preference.
The model encodes both playthroughs, including their path channels, and draws
one latent sample for each. The ranking head scores both orders using those
same samples. The preferred-first order has target 1 and the reverse order
has target 0. A predicted probability of at least 0.5 gives class 1, meaning
the first playthrough is predicted to be more fun.

Accuracy is the fraction of the ordered predictions that match their targets.
Binary F1 treats class 1 as positive and is `2 × TP / (2 × TP + FP + FN)`.
It is zero when the denominator is zero. The confusion matrix uses true
labels for rows and predicted labels for columns, both in order `[0, 1]`.
For example, `[[3, 1], [2, 2]]` yields accuracy `5/8` and F1 `4/7`.

The evaluator disables dropout and uses the checkpoint's reporting seed and
batch size for each split, following the
[training metrics](../../model-training/concat-latent-space/TRAINING.md#8-measurements-after-every-epoch).
Scores can differ from saved training metrics when evaluated on a different
device. For staged training, the report records the checkpoint's training phase.
A `vae_only` checkpoint scores with the ranking head at its initial weights.
