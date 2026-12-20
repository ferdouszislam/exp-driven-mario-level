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
# List checkpoint paths relative to the repository root or as absolute paths.
# Each results folder mirrors the checkpoint's path under selected-models/ without the .pt suffix.
# Checkpoints outside selected-models/ use their filename without the .pt suffix.
CHECKPOINTS=(
    "selected-models/rank-net/m3_sw_e33.pt"
    "selected-models/rank-net/m3_sw_sfk_e82.pt"
    "selected-models/rank-net/m3_sw_slk_e79.pt"
    "selected-models/rank-net/m4_sw_e80.pt"
    "selected-models/rank-net/m4_sw_sfk_e85.pt"
    "selected-models/rank-net/m4_sw_slk_e77.pt"
)

fail() {
    printf '%s\n' "$1" >&2
    exit 1
}

[[ -f generate-unranked/generate_unranked.py ]] || fail "Submit run_evaluations.sh from the repository root."
[[ -f evaluation/accuracy-f1/evaluate.py ]] || fail "Missing evaluator evaluation/accuracy-f1/evaluate.py"
[[ -f evaluation/cnn-observe/evaluate.py ]] || fail "Missing evaluator evaluation/cnn-observe/evaluate.py"
[[ -f generate-ranked/generate_ranked.py ]] || fail "Missing generator generate-ranked/generate_ranked.py"

checkpoint_count=${#CHECKPOINTS[@]}
(( checkpoint_count > 0 )) || fail "Add at least one checkpoint path to CHECKPOINTS."
[[ $LEVEL_COUNT =~ ^[1-9][0-9]*$ ]] || fail "LEVEL_COUNT must be a positive integer."

output_names=()
for index in "${!CHECKPOINTS[@]}"; do
    checkpoint=${CHECKPOINTS[index]}
    [[ -f "$checkpoint" && -r "$checkpoint" ]] || fail "Checkpoint is missing or unreadable: $checkpoint"
    filename=${checkpoint##*/}
    output_name=${filename%.pt}
    checkpoint_dir=$(cd -- "$(dirname -- "$checkpoint")" >/dev/null && pwd)
    case "$checkpoint_dir" in
        */selected-models/*) output_name="${checkpoint_dir#*/selected-models/}/$output_name" ;;
    esac
    case "$output_name" in
        ""|.|..|*/.|*/..|*/|*\\*) fail "Checkpoint path cannot be used as a results folder path: $checkpoint" ;;
    esac
    for previous_name in "${output_names[@]}"; do
        [[ "$output_name" != "$previous_name" ]] || fail "Duplicate results folder path '$output_name'. Use distinct checkpoint paths."
    done
    output_names[index]=$output_name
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

ranked_failures=()
checkpoint_number=0
for index in "${!CHECKPOINTS[@]}"; do
    checkpoint=${CHECKPOINTS[index]}
    output_name=${output_names[index]}
    checkpoint_number=$(( checkpoint_number + 1 ))

    # printf '\n[%s/%s] %s\n' "$checkpoint_number" "$checkpoint_count" "$output_name"
    # printf 'Generating %s unranked levels from %s\n' "$LEVEL_COUNT" "$checkpoint"
    # python -u generate-unranked/generate_unranked.py \
    #     --checkpoint="$checkpoint" --count="$LEVEL_COUNT" --output-name="$output_name" --device cuda

    printf 'Running accuracy-f1\n'
    python -u evaluation/accuracy-f1/evaluate.py --output-name="$output_name" --device cuda -- "$checkpoint"

    printf 'Running cnn-observe\n'
    python -u evaluation/cnn-observe/evaluate.py --output-name="$output_name" -- "$checkpoint"

    printf 'Generating ranked levels from %s\n' "$checkpoint"
    python -u generate-ranked/generate_ranked.py \
        --checkpoint="$checkpoint" --output-name="$output_name" --device cuda || {
        printf 'Ranked generation exited with code %s for %s.\n' "$?" "$checkpoint" >&2
        ranked_failures+=("$checkpoint")
    }
done

if (( ${#ranked_failures[@]} > 0 )); then
    printf '\nRanked generation failed for %s of %s checkpoint(s).\n' "${#ranked_failures[@]}" "$checkpoint_count" >&2
    printf '  %s\n' "${ranked_failures[@]}" >&2
    exit 1
fi

printf '\nCompleted generation and evaluation for %s checkpoint(s).\n' "$checkpoint_count"
