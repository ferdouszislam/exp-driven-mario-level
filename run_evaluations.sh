#!/bin/bash
#SBATCH --account=def-drafiei
#SBATCH --gpus=h100:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=4G
#SBATCH --time=01:00:00
#SBATCH --job-name=mario_eval
#SBATCH --output=logs/%x-%j.out

set -e

LEVEL_COUNT=1000
# Each row is a checkpoint path followed by its folder name under results/.
# Relative paths start at the repository root.
CHECKPOINTS=(
    "selected-models/m0_softmax_wpenalty_e92.pt" "m0_softmax_wpenalty_e92"
    "selected-models/m0_softmax_wpenalty_staged_fixed_kl_e88.pt" "m0_softmax_wpenalty_staged_fixed_kl_e88"
    "selected-models/m2_softmax_wpenalty_e37.pt" "m2_softmax_wpenalty_e37"
    "selected-models/m2_softmax_wpenalty_staged_linear_kl_e124.pt" "m2_softmax_wpenalty_staged_linear_kl_e124"
)

level_evaluators=(
    diversity-era-linearity-leniency
    novelty-mean-min-norm-hamming
)

fail() {
    printf '%s\n' "$1" >&2
    exit 1
}

[[ -f generate-unranked/generate_unranked.py ]] || fail "Submit run_evaluations.sh from the repository root."
for evaluator in accuracy-f1 "${level_evaluators[@]}"; do
    [[ -f "evaluation/$evaluator/evaluate.py" ]] || fail "Missing evaluator evaluation/$evaluator/evaluate.py"
done

entry_count=${#CHECKPOINTS[@]}
if (( entry_count == 0 || entry_count % 2 != 0 )); then
    fail "Add at least one checkpoint path and output name pair to CHECKPOINTS."
fi
[[ $LEVEL_COUNT =~ ^[1-9][0-9]*$ ]] || fail "LEVEL_COUNT must be a positive integer."

for (( index = 0; index < entry_count; index += 2 )); do
    checkpoint=${CHECKPOINTS[index]}
    output_name=${CHECKPOINTS[index + 1]}
    [[ -f "$checkpoint" && -r "$checkpoint" ]] || fail "Checkpoint is missing or unreadable: $checkpoint"
    case "$output_name" in
        ""|.|..|*/*|*\\*) fail "Use a single folder name under results/: '$output_name'" ;;
    esac
    for (( previous = 1; previous < index; previous += 2 )); do
        [[ "$output_name" != "${CHECKPOINTS[previous]}" ]] || fail "Duplicate output name: $output_name"
    done
done

module load python/3.11 cuda/12.2
source "$HOME/ENV/bin/activate"

python -u - <<'PY'
import torch

if not torch.cuda.is_available():
    raise SystemExit("CUDA is unavailable. Check the GPU allocation and PyTorch environment.")

print(f"GPU: {torch.cuda.get_device_name()}")
print(f"PyTorch {torch.__version__}, CUDA {torch.version.cuda}, cuDNN {torch.backends.cudnn.version()}")
PY

checkpoint_count=$(( entry_count / 2 ))
for (( index = 0; index < entry_count; index += 2 )); do
    checkpoint=${CHECKPOINTS[index]}
    output_name=${CHECKPOINTS[index + 1]}
    generated_dir="generate-unranked/results/$output_name"

    printf '\n[%s/%s] %s\n' "$(( index / 2 + 1 ))" "$checkpoint_count" "$output_name"
    printf 'Generating %s levels from %s\n' "$LEVEL_COUNT" "$checkpoint"
    python -u generate-unranked/generate_unranked.py \
        --checkpoint="$checkpoint" --count="$LEVEL_COUNT" --output-name="$output_name" --device cuda

    printf 'Running accuracy-f1\n'
    python -u evaluation/accuracy-f1/evaluate.py --output-name="$output_name" --device cuda -- "$checkpoint"

    for evaluator in "${level_evaluators[@]}"; do
        printf 'Running %s\n' "$evaluator"
        python -u "evaluation/$evaluator/evaluate.py" "$generated_dir" --output-name="$output_name"
    done
done

printf '\nCompleted generation and evaluation for %s checkpoint(s).\n' "$checkpoint_count"
