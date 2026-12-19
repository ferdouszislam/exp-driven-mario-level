# exp-driven-mario-level

Experience-driven Mario level generation using convolutional variational autoencoders (CNN-VAEs), player paths, and pairwise human fun preferences. This project includes dataset preparation, model training, experiment analysis, and level reconstruction and generation.

## Project structure

```text
exp-driven-mario-level/
├── datasets/
│   └── fun-study-dataset-analysis/          # Dataset documentation and tools
│       ├── Mario-Fun-Study/                # Source levels, player traces, and annotations
│       ├── preprocessed_dataset/           # Prepared training, validation, and test pairs
│       ├── encoding_level_images/          # Rendered dataset examples
│       ├── preprocess_dataset.py          # Build the training representation and splits
│       ├── encoding_to_level_image.py      # Render encoded levels and paths
│       ├── baseline_metrics.py             # Calculate reconstruction and ranking baselines
│       └── tests/                          # Preprocessing and rendering checks
├── model-training/
│   ├── concat-latent-space/
│   │   ├── initial_model_architecture/         # M0 base architecture
│   │   ├── initial_model_architecture_softmax/
│   │   ├── initial_model_architecture_weighted/
│   │   ├── initial_model_architecture_softmax_weighted/
│   │   ├── initial_model_architecture_softmax_weighted_staged_fixed_kl/
│   │   ├── initial_model_architecture_softmax_weighted_staged_linear_kl/
│   │   ├── model_arch_1/                       # M1 base architecture
│   │   ├── model_arch_1_softmax/
│   │   ├── model_arch_1_weighted/
│   │   ├── model_arch_1_softmax_weighted/
│   │   ├── model_arch_2/                       # M2 base architecture
│   │   ├── model_arch_2_softmax/
│   │   ├── model_arch_2_weighted/
│   │   ├── model_arch_2_softmax_weighted/
│   │   ├── model_arch_2_architecture_softmax_weighted_staged_fixed_kl/
│   │   ├── model_arch_2_architecture_softmax_weighted_staged_linear_kl/
│   │   ├── model_arch_3_softmax_weighted/      # M3 joint training
│   │   ├── model_arch_3_softmax_weighted_staged_fixed_kl/
│   │   ├── model_arch_3_softmax_weighted_staged_linear_kl/
│   │   ├── model_arch_4_softmax_weighted/      # M4 joint training
│   │   ├── model_arch_4_softmax_weighted_staged_fixed_kl/
│   │   ├── model_arch_4_softmax_weighted_staged_linear_kl/
│   │   ├── data.py                            # Shared dataset loading
│   │   ├── plotting.py                        # Training curves
│   │   ├── staged_training.py                 # Shared staged training schedules
│   │   ├── reconstruction_previews.py         # Shared preview helpers
│   │   └── tests/                             # Model and pipeline checks
│   ├── rank-net/                           # Shared per-level RankNet scoring
│   │   ├── model_arch_3_softmax_weighted/
│   │   ├── model_arch_3_softmax_weighted_staged_fixed_kl/
│   │   ├── model_arch_3_softmax_weighted_staged_linear_kl/
│   │   ├── model_arch_4_softmax_weighted/
│   │   ├── model_arch_4_softmax_weighted_staged_fixed_kl/
│   │   ├── model_arch_4_softmax_weighted_staged_linear_kl/
│   │   └── tests/                         # RankNet scoring and checkpoint checks
│   ├── analyze_runs.py                    # Compare saved experiment results
│   ├── ANALYZE_RUNS.md                    # Run analysis guide
│   ├── generate_levels.py                 # Reconstruct and generate from checkpoints
│   └── RECONSTRUCTION_AND_GENERATION.md   # Checkpoint generation guide
├── selected-models/                       # Six selected M3/M4 checkpoints and older checkpoints in old/
├── generate-unranked/
│   └── generate_unranked.py               # Sample levels from a checkpoint's latent prior
├── generate-ranked/
│   └── generate_ranked.py                 # Generate a level for each source preference pair
├── evaluation/
│   ├── accuracy-f1/                       # Fun-preference prediction on the dataset splits
│   ├── cnn-observe/                       # First-convolution activations
│   ├── diversity-era-linearity-leniency/   # Linearity and leniency expressive range
│   ├── novelty-mean-min-norm-hamming/      # Novelty relative to training levels
│   ├── playability-a-star-baumgarted/      # A* agent playability
│   ├── player-exp-coeff-a-v-aprime/        # Paired player-experience metrics
│   ├── player-exp-era-a-v-aprime/          # Expressive range for A and A′
│   └── player-exp-era-a-v-aprime-v-b/      # Expressive range for A, A′, and B
├── reports/                               # Project proposal and final report PDFs and LaTeX sources
├── logs/                                  # Slurm job logs
├── run_models.sh                          # Slurm training array for six M3/M4 pipelines
├── run_evaluations.sh                     # Slurm checkpoint scoring, CNN inspection, and ranked generation
├── COMPUTE_CANADA_INSTRUCTIONS.md          # Cluster setup, job submission, and result transfer
├── requirements.txt                       # Shared Python dependencies
└── LICENSE
```

Each of the 28 training pipelines contains a `model.py`, a `train.py`, and a `hyperparameter-combinations.txt`. The `_softmax` variants use categorical tile predictions. The `_weighted` variants add tile reconstruction penalties. Staged variants use either a fixed KL weight or a linear KL warm-up. The six RankNet pipelines use shared per-level scoring and the difference between two scores to predict a preference. Shared training utilities and the original architecture notes live in `model-training/concat-latent-space/`. The standalone run analysis and checkpoint generation scripts and guides live in `model-training/`.

Training defaults to `runs/` inside each pipeline folder. The current Slurm array writes to `model-training/rank-net/runs/`. Run analysis writes to `run-analysis/` beside the runs folder it reads. The standalone generators write to `results/` under `generate-unranked/` and `generate-ranked/` by default.

## Where to start

| Task | Guide |
|---|---|
| Understand the dataset and fun labels | [Dataset overview](datasets/fun-study-dataset-analysis/dataset-explained.md) |
| Prepare training data | [Preprocessing](datasets/fun-study-dataset-analysis/PREPROCESSING.md) |
| Visualize encoded levels and paths | [Level rendering](datasets/fun-study-dataset-analysis/ENCODING_TO_LEVEL_IMAGE.md) |
| Review baseline measurements | [Baseline metrics](datasets/fun-study-dataset-analysis/baseline-metrics.md) |
| Set up the environment and choose a model | [Training guide and architecture index](model-training/concat-latent-space/TRAINING.md) |
| Train the RankNet variants | [RankNet training and architecture guide](model-training/rank-net/README.md) |
| Submit jobs and retrieve results on Compute Canada | [Cluster instructions](COMPUTE_CANADA_INSTRUCTIONS.md), [Training launcher](run_models.sh), [Evaluation launcher](run_evaluations.sh) |
| Compare completed experiments | [Saved-run analysis](model-training/ANALYZE_RUNS.md) |
| Find a saved model to generate levels or evaluate | [Selected checkpoints](selected-models/) |
| Reconstruct inputs or sample levels from a training run | [Post-training reconstruction and generation](model-training/RECONSTRUCTION_AND_GENERATION.md) |
| Sample levels from a single checkpoint | [Unranked generation](generate-unranked/README.md) |
| Generate a level for each source preference pair | [Ranked generation](generate-ranked/README.md) |
| Score a checkpoint on all three splits | [Fun preference accuracy and F1](evaluation/accuracy-f1/README.md) |
| Inspect a checkpoint's strongest first-convolution responses | [First convolution observations](evaluation/cnn-observe/README.md) |
| Measure generated level properties | [Linearity and leniency](evaluation/diversity-era-linearity-leniency/README.md), [Novelty](evaluation/novelty-mean-min-norm-hamming/README.md), [A* playability](evaluation/playability-a-star-baumgarted/README.md) |
| Compare generated levels with their source pairs | [Paired player-experience metrics](evaluation/player-exp-coeff-a-v-aprime/README.md), [A and A′ expressive range](evaluation/player-exp-era-a-v-aprime/README.md), [A, A′, and B expressive range](evaluation/player-exp-era-a-v-aprime-v-b/README.md) |
| Read the research plan | [Project proposal PDF](reports/player-exp-pairwise-cnn-vae-pcgml-proposal.pdf), [Proposal LaTeX ZIP](reports/player-exp-pairwise-cnn-vae-pcgml-proposal.zip) |
| Read the project findings | [Final report PDF](reports/Player_Experience_Driven_Mario_Level_Generation_using_Multi_tail_CNN_VAE.pdf), [Final report LaTeX ZIP](reports/Player_Experience_Driven_Mario_Level_Generation_using_Multi_tail_CNN_VAE.zip) |

For generation and evaluation examples that take a checkpoint, use a `.pt` file from `selected-models/` or from your own training run.
