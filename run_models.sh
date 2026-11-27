#!/bin/bash
#SBATCH --account=def-drafiei
#SBATCH --gpus=h100:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=00:30:00
#SBATCH --array=0-3
#SBATCH --job-name=mario_vae_arr
#SBATCH --output=logs/%x-%A_%a.out

mkdir -p logs
module load python/3.11 cuda/12.2
source ~/ENV/bin/activate

cd ~/scratch/exp-driven-mario-level

SCRIPTS=(
    "model-training/initial_model_architecture_softmax_weighted_staged_fixed_kl/train.py --output-dir model-training/runs/initial_model_architecture_softmax_weighted_staged_fixed_kl_target --checkpoint-start-epoch 85 --checkpoint-end-epoch 130"
    "model-training/initial_model_architecture_softmax_weighted_staged_linear_kl/train.py --output-dir model-training/runs/initial_model_architecture_softmax_weighted_staged_linear_kl_target --checkpoint-start-epoch 85 --checkpoint-end-epoch 130"
    "model-training/model_arch_2_architecture_softmax_weighted_staged_fixed_kl/train.py --output-dir model-training/runs/model_arch_2_architecture_softmax_weighted_staged_fixed_kl_target --checkpoint-start-epoch 85 --checkpoint-end-epoch 130"
    "model-training/model_arch_2_architecture_softmax_weighted_staged_linear_kl/train.py --output-dir model-training/runs/model_arch_2_architecture_softmax_weighted_staged_linear_kl_target --checkpoint-start-epoch 85 --checkpoint-end-epoch 130"
)

CURRENT_SCRIPT=${SCRIPTS[$SLURM_ARRAY_TASK_ID]}
echo "Starting $CURRENT_SCRIPT at $(date)"
python -u $CURRENT_SCRIPT
echo "Finished $CURRENT_SCRIPT at $(date)"
