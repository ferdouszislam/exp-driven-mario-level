#!/bin/bash
#SBATCH --account=def-drafiei
#SBATCH --gpus=h100:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=00:30:00
#SBATCH --array=0-5
#SBATCH --job-name=mario_vae_arr
#SBATCH --output=logs/%x-%A_%a.out

mkdir -p logs
module load python/3.11 cuda/12.2
source ~/ENV/bin/activate

cd ~/scratch/exp-driven-mario-level

SCRIPTS=(
    "model-training/rank-net/model_arch_3_softmax_weighted/train.py --output-dir model-training/rank-net/runs-target/model_arch_3_softmax_weighted --checkpoint-start-epoch 33 --checkpoint-end-epoch 33"
    "model-training/rank-net/model_arch_3_softmax_weighted_staged_fixed_kl/train.py --output-dir model-training/rank-net/runs-target/model_arch_3_softmax_weighted_staged_fixed_kl --checkpoint-start-epoch 82 --checkpoint-end-epoch 82"
    "model-training/rank-net/model_arch_3_softmax_weighted_staged_linear_kl/train.py --output-dir model-training/rank-net/runs-target/model_arch_3_softmax_weighted_staged_linear_kl --checkpoint-start-epoch 79 --checkpoint-end-epoch 79"
    "model-training/rank-net/model_arch_4_softmax_weighted/train.py --output-dir model-training/rank-net/runs-target/model_arch_4_softmax_weighted --checkpoint-start-epoch 80 --checkpoint-end-epoch 80"
    "model-training/rank-net/model_arch_4_softmax_weighted_staged_fixed_kl/train.py --output-dir model-training/rank-net/runs-target/model_arch_4_softmax_weighted_staged_fixed_kl --checkpoint-start-epoch 85 --checkpoint-end-epoch 85"
    "model-training/rank-net/model_arch_4_softmax_weighted_staged_linear_kl/train.py --output-dir model-training/rank-net/runs-target/model_arch_4_softmax_weighted_staged_linear_kl --checkpoint-start-epoch 77 --checkpoint-end-epoch 77"
)

CURRENT_SCRIPT=${SCRIPTS[$SLURM_ARRAY_TASK_ID]}
echo "Starting $CURRENT_SCRIPT at $(date)"
python -u $CURRENT_SCRIPT
echo "Finished $CURRENT_SCRIPT at $(date)"
