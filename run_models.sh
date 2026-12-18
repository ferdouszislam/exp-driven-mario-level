#!/bin/bash
#SBATCH --account=def-drafiei
#SBATCH --gpus=h100:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=00:05:00
#SBATCH --array=0-5
#SBATCH --job-name=mario_vae_arr
#SBATCH --output=logs/%x-%A_%a.out

mkdir -p logs
module load python/3.11 cuda/12.2
source ~/ENV/bin/activate

cd ~/scratch/exp-driven-mario-level

SCRIPTS=(
    "model-training/concat-latent-space/model_arch_3_softmax_weighted/train.py --output-dir model-training/concat-latent-space/runs_final_target/model_arch_3_softmax_weighted --checkpoint-start-epoch 20 --checkpoint-end-epoch 20"
    "model-training/concat-latent-space/model_arch_3_softmax_weighted_staged_fixed_kl/train.py --output-dir model-training/concat-latent-space/runs_final_target/model_arch_3_softmax_weighted_staged_fixed_kl --checkpoint-start-epoch 79 --checkpoint-end-epoch 79"
    "model-training/concat-latent-space/model_arch_3_softmax_weighted_staged_linear_kl/train.py --output-dir model-training/concat-latent-space/runs_final_target/model_arch_3_softmax_weighted_staged_linear_kl --checkpoint-start-epoch 121 --checkpoint-end-epoch 121"
    "model-training/concat-latent-space/model_arch_4_softmax_weighted/train.py --output-dir model-training/concat-latent-space/runs_final_target/model_arch_4_softmax_weighted --checkpoint-start-epoch 81 --checkpoint-end-epoch 81"
    "model-training/concat-latent-space/model_arch_4_softmax_weighted_staged_fixed_kl/train.py --output-dir model-training/concat-latent-space/runs_final_target/model_arch_4_softmax_weighted_staged_fixed_kl --checkpoint-start-epoch 80 --checkpoint-end-epoch 80"
    "model-training/concat-latent-space/model_arch_4_softmax_weighted_staged_linear_kl/train.py --output-dir model-training/concat-latent-space/runs_final_target/model_arch_4_softmax_weighted_staged_linear_kl --checkpoint-start-epoch 120 --checkpoint-end-epoch 120"
)

CURRENT_SCRIPT=${SCRIPTS[$SLURM_ARRAY_TASK_ID]}
echo "Starting $CURRENT_SCRIPT at $(date)"
python -u $CURRENT_SCRIPT
echo "Finished $CURRENT_SCRIPT at $(date)"
