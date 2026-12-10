# First convolution observations

Run from the repository root with the [project Python environment](../../requirements.txt).
Pass one saved model checkpoint, such as a checkpoint in [selected-models](../../selected-models/).

```bash
.venv/bin/python evaluation/cnn-observe/evaluate.py \
  selected-models/m2_softmax_wpenalty_staged_linear_kl_e124.pt \
  --seed 7 \
  --output-name m2_softmax_wpenalty_staged_linear_kl_e124-train-seed-7
```

The evaluator samples five distinct pairs of level IDs from the preprocessed
[`train_set`](../../datasets/fun-study-dataset-analysis/preprocessed_dataset/train_set/).
To use another folder with the same layout, pass `--dataset path/to/pair-folder-root`.
Each pair folder directly inside it should contain `ranking.txt` with two level
IDs on separate lines and a `<level-id>.npy` encoding for each. Repeated pairs with
the same two IDs count once, regardless of order. The first folder in sorted
folder-name order supplies the encodings and the A/B order from `ranking.txt`.
The encodings use the checkpoint's tile and player-path channel order. The script
prints its sampling seed so you can repeat the selection with `--seed`.

Each run writes `pair_01.png` through `pair_05.png`, with the full encoded levels
A and B shown together in each PNG. `--output-name` is a folder path relative to
this evaluator's `results/` directory. If omitted, the folder name is the
checkpoint stem followed by the 12-character path hash used by the other
evaluators. Reruns in the same folder replace those five PNGs.

For each level, the evaluator runs the first `Conv2d` on CPU and finds the
largest raw response within each of the 32 output channels. The PNG shows the
model name and each level's ID above its image. Colored square outlines mark
the input windows for those responses. Filters that peak at the same position
share one outline.

See [EXPLAIN.md](EXPLAIN.md) for a worked example of how an output cell maps
back to the input level.
