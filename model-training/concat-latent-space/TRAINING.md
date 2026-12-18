# CNN-VAE and pairwise fun-ranking training

Each architecture has a dedicated, independently runnable pipeline folder:

| Folder | Architecture specification | Network |
|---|---|---|
| [initial_model_architecture/](initial_model_architecture/) | [initial_model_architecture.md](initial_model_architecture.md) | Four stages, GroupNorm, LeakyReLU |
| [model_arch_1/](model_arch_1/) | [model_arch_1.md](model_arch_1.md) | Three stages, LayerNorm, ReLU |
| [model_arch_2/](model_arch_2/) | [model_arch_2.md](model_arch_2.md) | Four stages, LayerNorm, ReLU |
| [initial_model_architecture_softmax/](initial_model_architecture_softmax/README.md) | [initial_model_architecture_softmax.md](initial_model_architecture_softmax.md) | Initial architecture with categorical tiles and binary path |
| [model_arch_1_softmax/](model_arch_1_softmax/README.md) | [model_arch_1_softmax.md](model_arch_1_softmax.md) | Architecture 1 with categorical tiles and binary path |
| [model_arch_2_softmax/](model_arch_2_softmax/README.md) | [model_arch_2_softmax.md](model_arch_2_softmax.md) | Architecture 2 with categorical tiles and binary path |
| [initial_model_architecture_weighted/](initial_model_architecture_weighted/README.md) | [initial_model_architecture.md](initial_model_architecture.md) | Initial architecture with conditional tile BCE weighting |
| [model_arch_1_weighted/](model_arch_1_weighted/README.md) | [model_arch_1.md](model_arch_1.md) | Architecture 1 with conditional tile BCE weighting |
| [model_arch_2_weighted/](model_arch_2_weighted/README.md) | [model_arch_2.md](model_arch_2.md) | Architecture 2 with conditional tile BCE weighting |
| [initial_model_architecture_softmax_weighted/](initial_model_architecture_softmax_weighted/README.md) | [initial_model_architecture_softmax.md](initial_model_architecture_softmax.md) | Initial architecture with conditional tile CE weighting |
| [model_arch_1_softmax_weighted/](model_arch_1_softmax_weighted/README.md) | [model_arch_1_softmax.md](model_arch_1_softmax.md) | Architecture 1 with conditional tile CE weighting |
| [model_arch_2_softmax_weighted/](model_arch_2_softmax_weighted/README.md) | [model_arch_2_softmax.md](model_arch_2_softmax.md) | Architecture 2 with conditional tile CE weighting |
| [model_arch_3_softmax_weighted/](model_arch_3_softmax_weighted/) | [model_arch3.md](model_arch3.md) | BatchNorm2d and ReLU with zero dropout |
| [model_arch_4_softmax_weighted/](model_arch_4_softmax_weighted/) | [model_arch_4.md](model_arch_4.md) | BatchNorm2d and ReLU with 0.2 dropout after both hidden FC activations |

Choose the folder for the model you want to train. Each contains its own `model.py`, `train.py`, and editable `hyperparameter-combinations.txt`. Running its `train.py` selects that architecture. Default training outputs go into that folder's `runs/`.

Architecture-agnostic utilities live once in `model-training/concat-latent-space/`: [data.py](data.py) loads the common dataset, [plotting.py](plotting.py) plots training histories, [generate_levels.py](generate_levels.py) loads saved checkpoints after training and creates reconstructions and new levels, [reconstruction_previews.py](reconstruction_previews.py) supplies the shared rendering helpers, and [analyze_runs.py](analyze_runs.py) ranks saved metrics from any selected runs folder. Analysis reports default to `run-analysis/` beside the selected runs folder.

The original three pipelines implement the joint training stage of the [project proposal](player-exp-pairwise-cnn-vae-pcgml-proposal.pdf). Their `_softmax` variants change the reconstruction output interpretation and loss as described in section 6. Six additional `_weighted` variants impose a larger tile loss for wrongly predicting ground or air at a cell with another true tile type. All twelve share the saved dataset and training conventions described below. Each has a shared encoder and decoder for the two playthroughs and a classifier that predicts whether the first playthrough is preferred to the second.

The workflow reads explicit training rows from the selected folder's `hyperparameter-combinations.txt`. Each data row specifies one complete run. The default is **100 epochs of joint training per combination**. Weighted softmax M0 and M2 also offer [150-epoch staged training](#staged-training-for-weighted-m0-and-m2). [Weighted softmax M3 and M4](#weighted-softmax-m3-and-m4) each offer joint training and both staged schedules. Every epoch records fitting and validation measurements, and each combination produces curves for losses, overall accuracy, and normalized tile Hamming distance. You choose a combination and epoch from those records. Each experiment starts with a fresh model and uses the same saved `train_set` and `validation_set` assignments. Supplying one or more pairs of checkpoint-range bounds enables model saving. Run `generate_levels.py` after training to reconstruct five fitting and five validation inputs and generate five new levels for every saved checkpoint.

## 1. Setup and commands

Install the shared project dependencies from the repository root. Reuse the root `.venv` if it exists:

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
```

Dependencies are centralized in the repository-root [requirements.txt](../../requirements.txt); preprocessing, rendering, analysis, and all model folders use the same root environment. The pinned dependencies match the installed root environment: PyTorch **2.15.0**, NumPy **2.3.4**, Matplotlib **3.11.2**, and Pillow **13.0.0**. Matplotlib generates each combination's `validation_curves.png`; Pillow supports the existing level renderer and checkpoint comparison sheets. The older per-folder requirements files forward to the root file.

Enter whichever architecture folder you want. For example, from the repository root:

```bash
cd model-training/concat-latent-space/model_arch_1
../../../.venv/bin/python train.py
```

Use any folder from the table in the `cd` command to select another model; for example, `cd model-training/concat-latent-space/model_arch_1_softmax` selects its categorical-tile variant. The command trains every row in that folder's `hyperparameter-combinations.txt` for 100 epochs and saves measurements and curves under its own `runs/<UTC-timestamp>/`. Checkpoint saving is disabled by default. Editing one folder's hyperparameter file or training constants affects that folder's subsequent runs.

The remaining training commands in this section run **inside your chosen architecture folder**. For a small end-to-end run, create a separate one-combination file and train with four original comparisons for two epochs, saving both epochs:

```bash
cat > /tmp/mario-smoke-hyperparameters.txt <<'EOF'
# learning_rate, lambda_rec, lambda_kl, lambda_rank
1e-4, 1, 1e-3, 1e-2
EOF

../../../.venv/bin/python train.py \
  --hyperparameters-file /tmp/mario-smoke-hyperparameters.txt \
  --num-training-samples 4 \
  --epochs 2 \
  --checkpoint-start-epoch 1 \
  --checkpoint-end-epoch 2 \
  --output-dir runs/smoke
```

Open `runs/smoke/REPORT.md` inside that model folder to see its curves. Then generate the checkpoint images separately:

```bash
../../../.venv/bin/python ../generate_levels.py --runs-dir runs/smoke
```

Each combination's `reconstructions/` directory contains the fitting, validation, and generated level images for both saved epochs. The temporary file leaves the folder's hyperparameter file unchanged. Use a fresh training output directory for another invocation.

The smoke file above is for the six pipelines without the `_weighted` suffix. When running a weighted pipeline, append its fifth value to the data row, for example `1e-4, 1, 1e-3, 1e-2, 3`; see the conditional-weighting rules in section 6. Its parser requires five columns.

For all combinations listed in the folder's main file, using the complete supplied training portion and the 100-epoch default, use

```bash
../../../.venv/bin/python train.py --output-dir runs/comparison_100_epochs
```

An explicit single-epoch checkpoint range can be exercised with four comparisons and two training epochs per combination:

```bash
../../../.venv/bin/python train.py \
  --num-training-samples 4 \
  --epochs 2 \
  --checkpoint-start-epoch 2 \
  --checkpoint-end-epoch 2 \
  --output-dir runs/comparison_checkpoint_check
```

That run saves one epoch-2 checkpoint per combination. To train for the default 100 epochs and save epochs 30 through 40 inclusive, use

```bash
../../../.venv/bin/python train.py \
  --checkpoint-start-epoch 30 \
  --checkpoint-end-epoch 40 \
  --output-dir runs/comparison_30_to_40
```

This saves **11 checkpoints per listed combination**. The window controls saving while each experiment completes its full training budget. Changing the hyperparameter file changes the number of combinations and total saved models.

To save two separate ranges, repeat the start and end flags:

```bash
../../../.venv/bin/python train.py \
  --checkpoint-start-epoch 10 \
  --checkpoint-end-epoch 20 \
  --checkpoint-start-epoch 50 \
  --checkpoint-end-epoch 60 \
  --output-dir runs/comparison_two_ranges
```

This saves **22 checkpoints per listed combination**, covering epochs 10–20 and 50–60 inclusive. Epochs between the ranges still train and produce measurements. You can also supply the same ranges as `--checkpoint-start-epoch 10 50 --checkpoint-end-epoch 20 60`. Starts and ends are paired by position: the first start with the first end, then the second start with the second end. All model-training pipelines accept both forms and the original single-range form. Overlapping ranges save each epoch only once.

Each output directory must be new or empty. Omit `--output-dir` to create a new UTC-timestamped directory under the selected model folder's `runs/`. The script rejects output inside the input dataset. Explicit relative paths, including `--output-dir` and `--hyperparameters-file`, resolve from your current working directory. Default dataset, hyperparameter, and run paths resolve from the selected script's location. View all flags or analyze completed runs with

```bash
../../../.venv/bin/python train.py --help
../../../.venv/bin/python ../analyze_runs.py --runs-dir runs
```

You can also launch a pipeline **from the repository root**:

```bash
.venv/bin/python model-training/concat-latent-space/model_arch_1/train.py
.venv/bin/python model-training/concat-latent-space/analyze_runs.py --runs-dir model-training/concat-latent-space/model_arch_1/runs
```

If your dataset is still the earlier 192-column export, rebuild and verify it **from the repository root** before starting a cropped-data run:

```bash
.venv/bin/python datasets/fun-study-dataset-analysis/preprocess_dataset.py --rebuild
.venv/bin/python datasets/fun-study-dataset-analysis/preprocess_dataset.py --verify-only
```

The default crop keeps the existing 232/58/73 train/validation/test comparison assignments and preference labels. Metrics and fingerprints from earlier 192-column runs describe a different input representation. Keep those artifacts with their saved configurations and use a new run directory for the cropped data.

### Staged training for weighted M0 and M2

Select the folder for your model and KL schedule.

| Model | Linear KL warm-up | Fixed KL |
|---|---|---|
| M0 weighted softmax | [Linear pipeline](initial_model_architecture_softmax_weighted_staged_linear_kl/README.md) | [Fixed pipeline](initial_model_architecture_softmax_weighted_staged_fixed_kl/README.md) |
| M2 weighted softmax | [Linear pipeline](model_arch_2_architecture_softmax_weighted_staged_linear_kl/README.md) | [Fixed pipeline](model_arch_2_architecture_softmax_weighted_staged_fixed_kl/README.md) |

Run the chosen folder's `train.py`. The example below starts from the repository root.

```bash
cd model-training/concat-latent-space/initial_model_architecture_softmax_weighted_staged_linear_kl
../../../.venv/bin/python train.py --epochs 150 \
  --checkpoint-start-epoch 75 150 --checkpoint-end-epoch 75 150
```

Each staged trainer defaults to 150 epochs per hyperparameter row and accepts `--epochs` of at least 2. The first half of the requested epoch budget, rounded down, trains the VAE on reconstruction and KL. The remaining epochs train the VAE and FC tail jointly and include the ranking loss. With the default budget, epoch 75 ends VAE-only training and epoch 76 starts joint training.

The linear schedule uses the first third of the VAE-only epochs, rounded up, for warm-up. The effective KL weight starts at zero in epoch 1 and reaches the row's `lambda_kl` in the final warm-up epoch. If the warm-up lasts one epoch, the target starts in epoch 2. The weight stays at the target through joint training. The fixed schedule uses the row's `lambda_kl` from epoch 1.

Each trainer reads the five-column hyperparameter file beside its `train.py` and uses the saved dataset split and inclusive checkpoint ranges. The example saves the final checkpoint of each phase for the 150-epoch budget. For a matched comparison, use the same hyperparameter rows and seed, then compare validation reconstruction and ranking metrics. The weighted total uses the active loss weights at each epoch.

Run configurations record the training mode and the lengths of the VAE-only phase and KL warm-up. Epoch histories, metrics CSVs, and checkpoints record `training_phase`, `effective_lambda_kl`, and `effective_lambda_rank`. VAE-only epochs report reconstruction and KL metrics. Ranking fields are omitted from their JSON measurements and are blank in CSV. Saved-run rankings use the joint epochs.

Default outputs go under `runs/<UTC-timestamp>/` inside the selected staged pipeline folder. Use `--output-dir` to choose a new or empty output directory.

### Weighted softmax M3 and M4

| Schedule | Architecture 3 | Architecture 4 |
|---|---|---|
| Joint, 100 epochs | [model_arch_3_softmax_weighted](model_arch_3_softmax_weighted/) | [model_arch_4_softmax_weighted](model_arch_4_softmax_weighted/) |
| Staged, fixed KL, 150 epochs | [model_arch_3_softmax_weighted_staged_fixed_kl](model_arch_3_softmax_weighted_staged_fixed_kl/) | [model_arch_4_softmax_weighted_staged_fixed_kl](model_arch_4_softmax_weighted_staged_fixed_kl/) |
| Staged, linear KL warm-up, 150 epochs | [model_arch_3_softmax_weighted_staged_linear_kl](model_arch_3_softmax_weighted_staged_linear_kl/) | [model_arch_4_softmax_weighted_staged_linear_kl](model_arch_4_softmax_weighted_staged_linear_kl/) |

Both architectures preserve the initial CNN-VAE's encoder and decoder dimensions, convolution settings, and latent size. They use `BatchNorm2d` after all four encoder convolutions and the first three decoder transposed convolutions, with ReLU as the hidden activation. The FC tail takes 64 concatenated latent features through hidden layers of 64 and 32 units and produces one raw preference logit. M3 uses no dropout. M4 uses dropout with probability 0.2 after each of its two hidden FC activations. All six pipelines use background-error-weighted tile cross-entropy and independent path BCE.

The joint trainers use reconstruction, KL, and ranking loss from epoch 1. The staged trainers train the VAE alone in epochs 1–75, then train it jointly with the FC tail in epochs 76–150. With a custom `--epochs`, the VAE-only phase uses half the total rounded down and joint training takes the remaining epochs. The fixed-KL trainers use the row's `lambda_kl` throughout. The linear schedule dedicates two thirds of the VAE-only epochs, rounded down with a minimum of one epoch, to warm-up. At the default budget it rises from zero at epoch 1 to the row's `lambda_kl` at epoch 50 and holds there for the remaining epochs. With a one-epoch warm-up, the target takes effect at epoch 2.

Before running a trainer, add at least one complete row to its local `hyperparameter-combinations.txt` template or pass a populated file with `--hyperparameters-file`. Each row uses this column order.

```text
learning_rate, lambda_rec, lambda_kl, lambda_rank, background_error_weight
```

Run the chosen folder's `train.py` with the root environment. This example runs from the repository root and saves checkpoints at the end of each phase.

```bash
.venv/bin/python model-training/concat-latent-space/model_arch_3_softmax_weighted_staged_linear_kl/train.py \
  --checkpoint-start-epoch 75 150 --checkpoint-end-epoch 75 150
```

## 2. Inputs and training/validation data access

The default dataset root is:

```text
datasets/fun-study-dataset-analysis/preprocessed_dataset/
```

The loader reads `channels.json` and the global `manifest.json`, then opens comparisons assigned to `train_set` and, when present, `validation_set`. It does not open test-set rankings or tensors. The default input location is resolved relative to `train.py`, so it also works when the script is launched from another working directory. `--dataset` can select a compatible preprocessed root containing `train_set/`, optional `validation_set/`, `channels.json`, and schema-version-2 `manifest.json`.

The separate `encoding_level_images/train_set/` directory contains three rendered PNG illustrations. The network uses the saved multi-hot `.npy` tensors in `preprocessed_dataset/train_set/`. PNG pixel colors and black path-marker strokes are not model inputs. See [PREPROCESSING.md](../../datasets/fun-study-dataset-analysis/PREPROCESSING.md) for how tensors and labels were formed.

The supplied `train_set` has **232 original comparisons**, comprising 67 Experiment I comparisons and 165 pairs derived from Experiment II rankings. The saved `validation_set` has **58 comparisons**: 10 from Experiment I and 48 from Experiment II. Together they contain the original 290 comparisons and 367 distinct participant-level playthroughs. The separate 73-comparison test set remains held out. Every comparison folder stores its own two `.npy` inputs and `ranking.txt`; the first line of that ranking file identifies the preferred level. A participant's path remains attached to its own level observation. Repeated level IDs are not merged across participants.

Each tensor has shape **`(22, 16, 176)`**, channels first, and contains source columns `16:192` after preprocessing removes the shared 16-column starting segment from every map. The path mask uses the same crop, with exported column `floor(x / 16) - 16`. Loading converts binary `uint8` values to `float32` values 0 or 1 without rescaling. Loading performs no further crop, interpolation, normalization of pixel intensities, or image augmentation. Uncropped 192-column exports are rejected; rebuild them with `preprocess_dataset.py --rebuild` before training.

Channels 0–20 have these literal tile symbols, in order:

```text
X S - % t T o Q @ U L 1 2 g k r K R y # |
```

Channel 21 is `PATH`, represented by `P` in path text. Exactly one of the first 21 bits is active at every cell. A visited cell also has its independent path bit active, so tile and path can coexist. The loader checks the saved codebook against this symbol order, exported shape, axis order, and path-channel index. The codebook also records the source dimensions and 16-column crop metadata.

The loader checks each train/validation folder inventory against its manifest entries, verifies ranking/level-ID agreement, and validates **all training and validation arrays** for shape, dtype, binary values, and one active geometry bit. This validation also runs when a low sample cap is used. Selected training arrays and all saved validation arrays are cached as float32 tensors. File paths must remain inside their assigned split directory. Shared `split_group_id` values or playthrough keys between training and saved validation are rejected.

## 3. Setting the number of training samples

Near the top of `train.py`, set:

```python
NUM_TRAINING_SAMPLES: int | None = None
```

`None` uses all 232 train comparisons. Set a positive integer, such as `4`, for a smaller run. `--num-training-samples 4` overrides the variable for one invocation. The number counts **original comparison folders before reversing their order**, rather than individual playthroughs or optimization batches. A request larger than the available comparison count is rejected. The cap applies only to `train_set`; all 58 saved validation comparisons are retained even for a small training run.

Selection preserves entire `split_group_id` groups. It sorts group IDs, shuffles them with `random.Random(seed)`, and greedily includes each whole group if it fits within the cap. Selected entries are then sorted by instance ID. The actual selected count can therefore fall below the requested maximum; it never exceeds the cap. A cap that cannot fit any complete group fails explicitly. The current training portion has 122 groups: 67 single-comparison groups and 55 three-comparison groups.

This rule keeps all pairs from the same ranking and all other linked observations together. The saved fitting/validation split uses the same grouping and is shared by all combinations. `run_config.json` records requested and actual comparison counts, `selected_train_comparisons.json` records the complete selected training entries, and `selected_validation_comparisons.json` records the saved validation entries.

## 4. Ordered inputs and targets

For every retained comparison `preferred > other`, training presents both views:

| Input A | Input B | Target y |
|---|---|---:|
| Preferred playthrough | Other playthrough | 1 |
| Other playthrough | Preferred playthrough | 0 |

Thus the complete `train_set` yields **464 ordered examples** with 232 targets of each class. The saved validation portion yields 116 ordered examples with 58 targets of each class. Reversal occurs after sample selection and after the fitting/validation split, so both orientations remain in the same group and partition. Fitting batches are shuffled each epoch, using a seeded DataLoader with `num_workers=0`.

Each original comparison has equal weight. There is no extra source-annotation normalization, duplicate removal, class weighting, or resampling. Consequently, a three-pair annotation contributes three original comparisons, exactly as stored in the prepared dataset. Reversing every pair doubles all comparison contributions equally. Repeated appearances of a playthrough remain part of their respective comparison losses.

## 5. Model architectures

The `model.py` in your selected pipeline implements the corresponding specification. The dimensions, normalization, activations, dropout placement, and parameter counts differ as follows:

| Pipeline / checkpoint architecture version | Encoder channels | Normalization and hidden activations | FC-Tail dropout | Parameters |
|---|---|---|---|---:|
| [initial_model_architecture_crop16](initial_model_architecture.md) | 22 → 32 → 64 → 128 → 128 | GroupNorm with 8 groups; LeakyReLU(0.2) | 0.1 after hidden layer 1 | 1,117,591 |
| [model_arch_1_crop16](model_arch_1.md) | 22 → 32 → 64 → 32 | LayerNorm over each full feature map; ReLU | 0.2 after hidden layers 1 and 2 | 533,175 |
| [model_arch_2_crop16](model_arch_2.md) | 22 → 32 → 64 → 128 → 128 | LayerNorm over each full feature map; ReLU | 0.2 after hidden layer 1 | 1,276,951 |

The three-stage variant ends at `(32, 2, 22)`; both four-stage variants end at `(128, 1, 11)`. Each flattens to 1,408 features, uses a 128-unit encoder hidden layer, and has separate 32-dimensional mean and log-variance heads. LayerNorm uses `eps=1e-5` with learned scale and bias for every normalized element. GroupNorm uses `eps=1e-5` with learned per-channel scale and bias.

All models use `(22, 16, 176)` inputs, 4×4 convolution kernels, stride 2, padding 1, and a 32-dimensional latent vector per playthrough. Both inputs pass independently through the same encoder parameters. Their sampled latent vectors use the same decoder parameters, and the same FC-Tail processes all ordered pairs. The diagonal Gaussian posterior is sampled by reparameterization:

```text
z = μ + exp(0.5 * log_var) * ε,   ε ~ N(0, I)
```

Each decoder projects the latent vector to 1,408 features, applies ReLU to that projection only in the `model_arch_1` family (base, `_softmax`, `_weighted`, and `_softmax_weighted`), reshapes it to its model's encoded shape, and reverses its encoder's spatial reductions to reconstruct exactly `(22, 16, 176)`. `decode` returns raw logits in every pipeline. The original pipelines use BCE-with-logits over all reconstruction channels. The `_softmax` pipelines also expose `decode_probabilities`, which applies softmax across tile channels 0–20 at each cell and sigmoid independently to path channel 21. Their layers and parameter counts match their corresponding base architecture; their checkpoint architecture versions append `_softmax` to the base version shown above. The weighted variants inherit their corresponding layers and append `_weighted` to that pipeline's checkpoint architecture version. The FC-Tail remains a scalar logit trained with BCE-with-logits; sigmoid gives `P(first playthrough preferred)` when reporting probabilities. All FC-Tails use sizes `64 → 64 → 32 → 1` on the concatenation `[z_A; z_B]`. Dropout is active during optimization and disabled during evaluation. There is no max pooling or unpooling. See the linked specifications for complete layer tables and checkpoint metadata.

## 6. Joint losses and their reductions

The optimizer minimizes:

```text
L_total = λ_rec × L_rec + λ_KL × L_KL + λ_rank × L_rank
```

For a batch containing `B` ordered examples:

1. **Original pipelines: reconstruction BCE.** Compute binary cross-entropy with logits independently for A and B. Each side is averaged over `B × 22 × 16 × 176` bits, then the two side losses are averaged. All geometry and path bits have equal weight. The loss remains binary cross-entropy across all channels, as specified in the proposal.
2. **KL divergence:** for each side and each example, compute `-0.5 × sum_j(1 + log_var_j - μ_j² - exp(log_var_j))`, summing over all 32 latent coordinates. Average over the batch, then average the A and B results. This measures divergence from the standard normal prior; it is not divided by 32.
3. **Ranking BCE:** compute binary cross-entropy with logits between the FC-Tail output and the ordered-pair target, averaged over the batch.

Training reports each component before the outer lambda weights, and their weighted total. Epoch losses average batch values using the number of ordered examples in each batch, so a shorter last batch receives its correct weight. Dropout and fresh posterior draws are active during optimization. Ranking gradients flow through both sampled latent vectors into the shared encoder and FC-Tail. Reconstruction gradients train the encoder and decoder, while the KL term trains the posterior parameters through the encoder.

The original loss implementation uses `torch.nn.functional.binary_cross_entropy_with_logits` with its mean reduction. See [loss_components and weighted_loss](initial_model_architecture/train.py) in each folder's `train.py`.

**For the three `_softmax` variants, replace reconstruction item 1 with categorical tiles plus a binary player path.** For each side, obtain tile class targets with `input[:, :21].argmax(dim=1)`. `F.cross_entropy(tile_logits, tile_targets)` computes the negative log softmax probability of the correct tile, averaged over `B × 16 × 176` cells. `F.binary_cross_entropy_with_logits(path_logits, path_targets)` computes sigmoid-based binary cross-entropy, also averaged over `B × 16 × 176` cells. Both functions consume raw logits and include their activations stably; do not pass already activated probabilities to either loss.

```text
L_tile = (mean_tile_CE_A + mean_tile_CE_B) / 2
L_path = (mean_path_BCE_A + mean_path_BCE_B) / 2
L_rec  = L_tile + L_path
```

`lambda_rec` weights that sum once in the joint loss. KL and ranking losses retain the definitions above. Histories and epoch CSVs record `reconstruction_loss`, `tile_cross_entropy`, and `path_bce`, replacing the original pipelines' `reconstruction_bce` field. Plotting and saved-run analysis recognize the appropriate reconstruction metric. The new reconstruction and total loss values are not directly comparable with the original 22-bit-averaged BCE values because the objective and reduction scale differ. Keep comparisons within the same reconstruction objective.

### Conditional penalty for wrong ground or air predictions

The six folders ending in `_weighted` use the same network layers as their corresponding base pipeline. Their extra hyperparameter, `background_error_weight`, is a finite multiplier at least 1. The supplied combinations copy the corresponding base folder's rows and append `3`. Edit that fifth column to choose the multiplier for each run. A value of `1` recovers the corresponding base reconstruction objective.

For every cell, determine the true tile with `input[:, :21].argmax(dim=1)` and the decoded tile with `logits[:, :21].argmax(dim=1)`. The background set is channels **0 (`X`, ground), 2 (`-`, empty air), and 19 (`#`, the literal solid alias)**. The literal mushroom stalk `|` at channel 20 remains a separate tile type. The cell gets weight `k = background_error_weight` only if its true tile is outside this background set and its decoded prediction is inside it. Every other cell has weight 1. Consequently coin-to-air and pipe-to-ground errors get the extra multiplier; coin-to-enemy, air-to-coin, and ground-to-air errors retain their ordinary loss.

Let `N = batch_size * 16 * 176`, `w_i` be that cell weight, and `path_BCE_i` be the usual independent path loss at cell `i`. For one side of a pair:

```text
weighted softmax:
L_rec = sum_i(w_i * tile_CE_i + path_BCE_i) / N

weighted original BCE:
L_rec = sum_i(w_i * sum_c=0..20(tile_BCE_i,c) + path_BCE_i) / (22 * N)
```

The weighted BCE objective multiplies all 21 tile-bit errors at an affected cell. The path bit keeps weight 1 even at that location. The denominators stay fixed; these objectives do not divide by the sum of cell weights. Both trainers average the side-A and side-B reconstruction losses, then apply `lambda_rec` in the existing joint loss. KL and ranking calculations keep their usual definitions. The shared implementation is [background_error_weighting.py](background_error_weighting.py).

This is a hard condition based on the winning tile prediction. Its mask is fixed during each backward pass; gradients flow through the CE/BCE errors and receive the chosen multiplier. The mask switches when the winning prediction changes. It also applies during fitting and validation reporting, using the same multiplier saved for that combination.

Weighted original pipelines retain the `reconstruction_bce` metric name. Weighted softmax pipelines retain `reconstruction_loss`, `tile_cross_entropy`, and `path_bce`; their tile metric already includes the conditional penalty. These component values exclude the outer lambda weights. Configurations, checkpoints, parameter-folder names, reports, and plot titles record `background_error_weight`. Compare reconstruction values with their objective and multiplier in view, along with Hamming distance and rendered reconstructions.

## 7. Independent experiments and the fixed split

The training rows are read at startup from the selected model folder's `hyperparameter-combinations.txt`. Each folder has its own editable copy. For the six pipelines without the `_weighted` suffix, each row supplies exactly four comma-separated numeric values in this order: **learning rate, reconstruction weight, KL weight, ranking weight**. For example, this file specifies exactly three runs:

```text
# learning_rate, lambda_rec, lambda_kl, lambda_rank
1e-4, 0.01, 0.001, 0.01
1e-4, 0.01, 0.001, 1
1e-4, 1, 0.001, 0.01
```

Add, edit, or remove complete rows to choose the runs. Training preserves the file's data-row order: the first row becomes `combination_01`, the second becomes `combination_02`, and so on. Comments and blank lines do not count as runs. The number of runs equals the number of listed data rows.

Each base pipeline's output folder is named `learning_rate_lambda_rec_lambda_kl_lambda_rank`, in that order. Weighted pipelines append `_background_error_weight`. Values between zero and one use scientific notation without zero-padded exponents; whole numbers omit `.0`. For example, `(1e-4, 1, 1e-3, 1)` produces `1e-4_1_1e-3_1/`, and the corresponding weighted row ending in `3` produces `1e-4_1_1e-3_1_3/`. Number formatting preserves the configured float precision so distinct parameter values retain distinct folder names. The sequential `combination_01`, `combination_02`, and later values remain experiment identifiers in metadata, reports, and console messages; `experiments.json` records each identifier's actual `directory`.

Weighted pipelines require a fifth column after those four values:

```text
# learning_rate, lambda_rec, lambda_kl, lambda_rank, background_error_weight
1e-4, 0.01, 0.001, 0.01, 3
1e-4, 0.01, 0.001, 0.01, 5
```

Use a dot for decimals, such as `0.01`. The commented header documents the required column order. Blank lines, full-line `#` comments, and inline `#` comments are allowed. Learning rates must be finite and positive; the three lambda weights must be finite and non-negative; `background_error_weight` must be finite and at least 1. Empty files, rows with the wrong number of numeric values (four for base pipelines, five for weighted pipelines), duplicate complete rows, and invalid numbers fail before loading the dataset or creating a run directory. Individual parameter values may occur in multiple different rows.

`--hyperparameters-file path/to/combinations.txt` selects another file for one invocation. The default file is resolved beside `train.py`, independently of the working directory. The source file path and the listed combinations, in file order, are saved in `run_config.json`; each combination's selected values are also saved in `config.json` and `experiments.json`. Editing the text file changes subsequent invocations.

Each combination receives a freshly initialized model and Adam optimizer. Resetting the configured seed, 42 by default, before each experiment gives the same initial model weights and fitting-data order across combinations. Adam uses its PyTorch defaults apart from the specified learning rate. The loss weights come from the combination's row and are applied according to the selected training mode.

The saved `validation_set` is authoritative: fitting uses the selected `train_set` comparisons, and validation uses all saved validation comparisons across all experiments. Training does not split `train_set` a second time. The preprocessing default takes 20% of the original 290 training comparisons using whole groups and seed 42, giving **232 fitting comparisons and 58 validation comparisons**. Both input orders are then generated inside their assigned portion. `run_config.json` records `validation_source` as `validation_set` and sets its internal `validation_fraction` to `null` because no internal split was performed.

Each combination fits on those 232 comparisons for its entire epoch budget. The fixed validation portion supports comparison of epochs and experiments. After all experiments finish, you choose the combination and epoch using the recorded measurements and curves. Every combination completes the requested epoch budget independently.

For legacy datasets without saved validation entries, training retains its internal split controlled by `--validation-fraction` (default `0.2`). It sorts and seeded-shuffles group IDs, then takes whole groups until reaching the target while retaining at least one fitting group. Indivisible groups can change the achieved fraction. If only one selected group is available in that legacy layout, validation measurements are recorded as `null`. In the saved layout, the training seed and sample cap do not change validation membership; change the preprocessing split to choose another validation set.

The main controls are available near the top of `train.py` and through the CLI.

| Control | Default | Meaning |
|---|---:|---|
| `DEFAULT_HYPERPARAMETERS` / `--hyperparameters-file` | `hyperparameter-combinations.txt` beside `train.py` | One explicit row per training run: four values for base pipelines, five for weighted pipelines |
| `NUM_TRAINING_SAMPLES` / `--num-training-samples` | `None` | Cap on original comparisons, preserving whole groups |
| `EPOCHS` / `--epochs` | 100 joint, 150 in the staged pipelines | Full epoch budget for every combination in the selected file |
| `CHECKPOINT_START_EPOCH` / `--checkpoint-start-epoch` | `None` | Optional inclusive start epochs; accept one value, several values, or repeated flags, paired with end epochs by position |
| `CHECKPOINT_END_EPOCH` / `--checkpoint-end-epoch` | `None` | Optional inclusive end epochs; supply the same number of values as start epochs |
| `--batch-size` | 16 | Ordered fitting examples per optimization batch |
| `--validation-fraction` | 0.2 | Fallback target fraction for legacy datasets without saved validation entries |
| `--seed` | 42 | Initialization, sample selection, split, and random-stream seed |
| `--device` | `auto` | CUDA when available, otherwise MPS when available, otherwise CPU |
| `--cpu-threads` | 4 | PyTorch CPU thread count |
| `--output-dir` | New timestamped directory | Root directory for all experiments in this invocation |

`--dataset` can select a compatible preprocessed root. The default dataset path is resolved relative to the script. An explicitly requested unavailable accelerator raises an error.

## 8. Measurements after every epoch

Each epoch first performs its optimization updates with dropout and fresh posterior samples active. The optimizer sees fitting comparisons. At the end of that epoch, the fixed model is measured separately on the complete fitting portion and the complete validation portion.

These two measurements use `model.eval()`, disabled gradients, and dropout off. Both use the reporting seed `(seed + 1) % (2**32)`, which is 43 by default. Reusing that seed at every epoch applies the same random noise sequence to the same input occurrences as model parameters evolve. Each pair's two sampled latent vectors are reused for both input orders. A playthrough appearing in several comparison folders is sampled separately for each occurrence.

The evaluator saves and restores random-number-generator states around measurement. The next optimization epoch therefore continues its training random streams from their previous state. Measurement leaves model parameters fixed.

For each measured pair, reconstruction loss and KL are calculated once and averaged over its two inputs. Ranking BCE averages the forward target-1 and reverse target-0 losses. Dataset losses then average over original comparisons. The total uses that combination's own weights and the reductions defined in section 6.

Every epoch prints fitting and validation values to the console and writes them to JSON and CSV. The recorded measurements include

- Weighted total loss, reconstruction loss, KL divergence, and ranking BCE; `_softmax` variants also record tile cross-entropy and path BCE separately.
- Overall ordered-pair accuracy.
- Binary F1-score for positive class 1.
- Normalized tile Hamming distance between input and reconstructed geometry.

Classification uses `sigmoid(logit) >= 0.5` to predict class 1 and assigns class 0 below that threshold. Class 1 means the first playthrough is preferred. Class 0 means the second playthrough is preferred. Both input orders contribute to the measurements. The confusion matrix has true-label rows and predicted-label columns ordered `[0, 1]`.

```text
correct_ordered_predictions = confusion_matrix[0][0] + confusion_matrix[1][1]
accuracy = correct_ordered_predictions / ordered_examples

TP = confusion_matrix[1][1]
FP = confusion_matrix[0][1]
FN = confusion_matrix[1][0]
f1_score = 2 × TP / (2 × TP + FP + FN)
```

Binary F1 uses `f1_score` and `f1_positive_label=1`. Its value is 0 when the denominator is zero. Saved `class_support` and `confusion_matrix` diagnostics provide the underlying label and prediction counts.

Normalized Hamming distance measures reconstruction differences at the **tile level**. For each playthrough occurrence, the input tile ID is the argmax of its one-hot geometry channels 0–20. The reconstructed tile ID is the argmax of the corresponding decoder logits over those same 21 channels, equivalently the argmax of their softmax probabilities in the new variants. The decoder reconstruction comes from the same current sampled latent used for the epoch's other measurements. Channel 21 records path occupancy and is excluded from this geometry comparison. Reconstruction loss continues to train both tiles and path as defined in section 6.

Each playthrough contributes all **16 × 176 = 2,816 tile positions**. For a measured portion containing `N` original comparisons, the normalized distance aggregates both playthroughs in every comparison.

```text
input_tile_i[r,c] = argmax(input_i[0:21,r,c])
reconstructed_tile_i[r,c] = argmax(reconstruction_logits_i[0:21,r,c])

normalized_hamming_distance =
    sum over 2*N playthrough occurrences and all tile positions
        of 1[input_tile_i[r,c] != reconstructed_tile_i[r,c]]
    / (2 * N * 16 * 176)
```

The saved `normalized_hamming_distance` is a floating-point value from 0 to 1. Zero means every reconstructed tile matches its input tile, and 1 means every position differs. Each occurrence of a reused playthrough contributes to the aggregate. The metric is measured separately on fitting and validation portions after every epoch, appears as `Hamming` in console output, and is included in epoch history, CSV measurements, final metrics, and checkpoint metrics.

The optimization loss averaged during an epoch can differ from that epoch's fitting measurement because optimization uses changing weights, active dropout, and fresh posterior draws. The fitting measurement uses the fixed model at the end of the epoch.

Python, NumPy, PyTorch, accelerator RNGs, and fitting-data shuffling are seeded. cuDNN benchmarking is disabled and its deterministic option is enabled when available. Numerical results can vary across devices, PyTorch releases, or batch sizes. The run records its environment and reporting convention.

## 9. Saved outputs, curves, and checkpoints

Each invocation creates one experiment root with the shared configuration and split.

| File | Contents |
|---|---|
| `run_config.json` | Dataset and fingerprint, requested/actual sample counts, source hyperparameter path and listed combinations in file order, epoch budget, checkpoint bounds and paired ranges, seeds, device, environment, architecture, and shared run settings |
| `channels.json` | Exact input channel codebook |
| `selected_train_comparisons.json` | Selected manifest entries with participant, playthrough, and grouping provenance |
| `selected_validation_comparisons.json` | Saved validation manifest entries when `validation_set` is present |
| `split.json` | Fixed fitting and validation memberships shared by all combinations |
| `experiments.json` | All combinations, their `pending`, `running`, `completed`, or `failed` status, and completed summaries with curve and checkpoint paths |
| `REPORT.md` | Human-readable run settings, links to each combination's six-panel fitting/validation curves, and a reminder to generate level images after training |

Each parameter-named directory, such as `1e-4_1e-2_1e-3_1e-2/`, contains its own outputs. Its folder name records the learning rate, reconstruction weight, KL weight, and ranking weight; weighted pipelines append the background-error multiplier, for example `1e-4_1e-2_1e-3_1e-2_3/`. The number of directories follows the listed rows.

| File | Contents |
|---|---|
| `config.json` | This combination's hyperparameters and experiment settings |
| `train_history.json` | One row per epoch containing `epoch`, optimization losses, full `train` metrics, `validation` metrics or `null`, and duration in seconds |
| `epoch_metrics.csv` | Optimization losses with the `optimization_` prefix and post-epoch losses, overall accuracy, binary F1, and `normalized_hamming_distance` with `train_` and `validation_` prefixes, plus duration |
| `train_metrics.json` | Complete fitting metrics at the final epoch, including normalized tile Hamming distance |
| `validation_metrics.json` | Complete validation metrics at the final epoch, including normalized tile Hamming distance, or JSON `null` for a single-group run |
| `train_predictions.csv` | Final-epoch ordered predictions for the fitting portion |
| `validation_predictions.csv` | Final-epoch ordered validation predictions when validation is available |
| `validation_curves.png` | A 3×2 figure for weighted total loss, reconstruction loss (original BCE or categorical tiles plus path BCE), KL divergence, ranking BCE, overall accuracy, and normalized tile Hamming distance, each showing fitting and available validation values against epoch number |
| `checkpoints/epoch_030.pt`, etc. | Optional model and optimizer state for each completed epoch within any configured inclusive checkpoint range, saved once per epoch |

Running `generate_levels.py` after training adds `reconstructions/index.json` and the level image directories described below. The training scripts save checkpoints and measurements without rendering these images.

The JSON history and complete epoch CSV are each replaced atomically after every epoch's measurements. This makes completed epoch measurements available while the experiment continues. Prediction CSV files summarize the final epoch. The history retains measurements for earlier epochs.

The overall-accuracy and normalized-Hamming-distance panels use a vertical range of 0–1. Higher accuracy indicates more correct preference predictions. Lower normalized Hamming distance indicates closer tile reconstruction. The filename `validation_curves.png` applies to newly generated outputs. Existing run directories retain their recorded artifacts.

The dataset SHA-256 fingerprint includes the codebook bytes, selected training-entry metadata, ranking bytes, and encoding bytes, plus the same information for all saved validation entries, with explicit boundaries between components.

Checkpoint saving is **disabled by default**. Both `CHECKPOINT_START_EPOCH` and `CHECKPOINT_END_EPOCH` near the top of each `train.py` default to `None`. Enable saving by supplying both CLI flags, using repeated flags or multiple values for multiple ranges. You can instead set both module constants to integer epochs for one range, or to lists for several ranges:

```python
CHECKPOINT_START_EPOCH = [10, 50]
CHECKPOINT_END_EPOCH = [20, 60]
```

For each bound, supplied CLI values replace that constant's defaults. The start and end lists must have the same number of values. Supplying only one bound raises an argument error. Every bound must be positive, and each end must be at least its corresponding start. Ranges may be supplied in any order and may overlap or extend beyond the training budget.

The bounds are inclusive. The actual checkpoint epochs are the union of the configured ranges intersected with completed training epochs; each selected epoch produces one checkpoint. For example, ranges 10–20 and 15–25 save 16 checkpoints, covering epochs 10–25 once each. A range entirely beyond the epoch budget produces no checkpoints. Default runs produce zero model checkpoint files at every training length.

The run and combination configurations, including the configuration embedded in each checkpoint, record `checkpoint_start_epoch` and `checkpoint_end_epoch` as lists, even for a single range, and the requested pairs in `checkpoint_ranges` (`[[10, 20], [50, 60]]` in JSON). When saving is disabled, the two bound fields are `null` in JSON and `checkpoint_ranges` is `[]`. These fields retain the requested ranges, including any portions beyond the epoch budget. The final report describes the ranges that fall within the run's epoch budget.

For float32 model parameters and two Adam moment tensors, checkpoint tensor storage is approximately `12 × parameter_count` bytes: **13.4 MB** for the initial architecture, **6.4 MB** for model_arch_1, and **15.3 MB** for model_arch_2. The explicit 30–40 range in section 1 saves 11 checkpoints per listed combination. Multiply the per-checkpoint size by the number of saved epochs and listed combinations, then allow for serialization overhead, reconstruction images, arrays, reports, and plots. These are decimal MB; serialized size varies with configuration metadata and library versions.

Each checkpoint contains `epoch`, `model_state_dict`, `optimizer_state_dict`, `config`, `channels`, `selected_instance_ids`, `fitting_instance_ids`, `validation_instance_ids`, `train_metrics`, and `validation_metrics`. The configuration and split memberships identify the experiment and data associated with that saved epoch. Architecture metadata identifies the selected model's version, normalization and its settings, channel counts, strides, activations, and dropout placement. Earlier 192-column checkpoints have different fully connected dimensions and require their original model definitions for restoration. They cannot be loaded into the cropped model; new training runs use the cropped export and a distinct architecture version. Check the full metadata together with the architecture label when choosing the matching definition.

### Reconstruct and generate levels after training

For a standalone guide with commands, options, output files, and troubleshooting,
see [RECONSTRUCTION_AND_GENERATION.md](RECONSTRUCTION_AND_GENERATION.md).

Run the shared [generate_levels.py](generate_levels.py) script **after training has finished and checkpoints have been saved**. From the repository root, this command scans every `checkpoints/` folder beneath `model-training/concat-latent-space/` and processes all saved `.pt` models:

```bash
.venv/bin/python model-training/concat-latent-space/generate_levels.py
```

To process just one architecture's runs or one completed run, supply `--runs-dir`:

```bash
.venv/bin/python model-training/concat-latent-space/generate_levels.py \
  --runs-dir model-training/concat-latent-space/model_arch_1/runs/smoke
```

To process one combination's checkpoint folder, use `--checkpoints-dir` instead. Replace the parameter folder below with the one from your actual run:

```bash
.venv/bin/python model-training/concat-latent-space/generate_levels.py \
  --checkpoints-dir model-training/concat-latent-space/model_arch_1/runs/smoke/1e-4_1_1e-3_1e-2/checkpoints
```

`--runs-dir` and `--checkpoints-dir` are mutually exclusive. `--device` accepts `auto`, `cpu`, `cuda`, or `mps`; `--cpu-threads` controls CPU threads. By default the script uses each checkpoint's recorded seed; `--seed` overrides it for another reproducible set of inputs and latent samples. Run `--help` to see the available flags.

Add `--output-dir PATH` to choose where results are saved. With `--checkpoints-dir`, that directory directly contains `train/`, `validation/`, `generated/`, and `index.json`. Recursive searches preserve each combination's path relative to the search root beneath `PATH`, keeping matching epoch names separate. Relative output paths resolve from your current working directory.

The script identifies the correct model using the checkpoint's architecture metadata and strictly restores its saved model weights. It reads the dataset location from the checkpoint configuration. If the dataset moved, for example after downloading results from a cluster, point to the current preprocessed dataset root:

```bash
.venv/bin/python model-training/concat-latent-space/generate_levels.py \
  --runs-dir model-training/concat-latent-space/model_arch_1/runs/smoke \
  --dataset datasets/fun-study-dataset-analysis/preprocessed_dataset \
  --device cpu
```

For each checkpoint, the script creates three groups:

- **Training reconstructions:** five distinct level IDs from the checkpoint's fitting comparisons, respecting its training-sample cap and excluding comparisons assigned to validation.
- **Validation reconstructions:** five distinct level IDs from that checkpoint's recorded validation comparisons. These can belong to the saved `validation_set` or to the internal validation portion of `train_set`, matching the training run.
- **Generated levels:** five independently sampled latent vectors from the standard normal prior, `z ~ N(0, I)`, passed directly to the decoder. These samples do not use an input level or the encoder.

For reconstructions, entries are sorted by instance ID and their playthroughs by level ID and playthrough key. The first occurrence of each level ID is retained, then five IDs are sampled without replacement using the seed. If fewer than five distinct IDs are available, all available levels are used without repetition. Empty validation produces a `samples.json` explaining the skip; fitting reconstructions and prior samples are still generated. The checkpoint's saved memberships determine the two portions, so the script does not create a new validation split or use test levels.

Each reconstruction encodes an input, draws one posterior latent sample, and decodes it. Inference uses evaluation mode and disabled gradients. Using the same seed and saved split across checkpoints gives consistent input selection and latent noise for comparison. The training process has already finished; level generation runs separately from optimization.

Decoder outputs become binary `(22, 16, 176)` encodings before rendering. The original pipelines select one tile using argmax over tile logits and set the independent path bit with `logit >= 0`. The `_softmax` pipelines use softmax over channels 0–20, then tile argmax; sigmoid over channel 21, then path probability `>= 0.5`. Both reconstructions and prior samples use the existing [encoding_to_level_image.py](../../datasets/fun-study-dataset-analysis/encoding_to_level_image.py) renderer. Black X markers show path occupancy.

By default, each combination keeps the outputs beside its `checkpoints/` folder. For an epoch-30 checkpoint, the layout is:

```text
checkpoints/
    epoch_030.pt
reconstructions/
    index.json
    train/
        epoch_030/
            01_input.png
            01_generated.png
            01_generated.npy
            ... through 05 when five fitting levels are available ...
            channels.json
            samples.json
            comparison.png
    validation/
        epoch_030/
            ... matching input/reconstruction files for validation levels ...
            channels.json
            samples.json
            comparison.png
    generated/
        epoch_030/
            ... five decoder-generated PNGs and encodings ...
            channels.json
            samples.json
            comparison.png
```

Each individual level PNG shows all 176 exported columns at 2816×256 pixels. Reconstruction sheets stack labeled original/reconstructed pairs; the generated sheet shows the five prior samples. The sample manifests record the checkpoint, epoch, seeds, decoding policy, output filenames, and the source input provenance where applicable. `channels.json` supplies the renderer's codebook. `reconstructions/index.json` lists the checkpoints and their outputs, and the console prints the saved sheet paths.

Rerunning the script with the same seed reproduces its outputs. It replaces its own checkpoint output directories after successfully generating the replacement files, keeping other checkpoints and the saved training results in place. The training report continues to describe metrics and checkpoint ranges; generated image paths are recorded in the reconstruction index.

To inspect a checkpoint, run Python from the matching architecture folder and load an epoch produced by that folder. For example, after the explicit 30–40 range command above, select a parameter folder from its run:

```python
from pathlib import Path
import torch
from model import PairwiseCNNVAE, architecture_metadata

# Replace this path with the parameter folder and epoch selected from your run.
checkpoint_path = Path("runs/comparison_30_to_40/3e-4_1e-1_1e-4_1e-2/checkpoints/epoch_030.pt")
checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
assert checkpoint["config"]["architecture"] == architecture_metadata()

model = PairwiseCNNVAE()
model.load_state_dict(checkpoint["model_state_dict"])
model.eval()
print(checkpoint["config"])
print(checkpoint["fitting_instance_ids"])
print(checkpoint["validation_instance_ids"])
print(checkpoint["train_metrics"])
print(checkpoint["validation_metrics"])
```

The architecture assertion checks the complete saved model definition against your selected folder. Choose the parameter folder and epoch from your actual run; the path above is illustrative. `map_location="cpu"` maps saved model and optimizer tensors to CPU during loading.

## 10. Verification and existing artifacts

Run the behavioral checks from the repository root.

```bash
.venv/bin/python -m unittest discover -s model-training/concat-latent-space/tests -v

PYTHONPATH=datasets/fun-study-dataset-analysis \
  .venv/bin/python -m unittest discover \
  -s datasets/fun-study-dataset-analysis/tests -v
```

The checks cover model dimensions and shared weights, normalization and activations, loss gradients, explicit-row parsing and ordering, parameter-named output folders, checkpoint serialization, separate checkpoint-based reconstruction and generation, crop alignment, grouped splits, rebuild behavior, and preservation of training random streams.

The two-epoch training command and subsequent `generate_levels.py` command in section 1 provide a reproducible one-combination check of per-epoch measurements, JSON/CSV export, curves, checkpoints, fitting and validation reconstructions, and prior samples. Use a fresh training output directory for each training invocation.

Existing directories under `model-training/concat-latent-space/runs/` contain artifacts from earlier training workflows. Their saved configurations and reports identify the procedure and metric schema used for those runs. Those artifacts remain in place. New runs default to the selected architecture folder's `runs/`. To analyze earlier root-level runs, use the shared `../analyze_runs.py` with `--runs-dir ../runs` from inside a model folder, or pass an absolute runs path. See [ANALYZE_RUNS.md](ANALYZE_RUNS.md).
