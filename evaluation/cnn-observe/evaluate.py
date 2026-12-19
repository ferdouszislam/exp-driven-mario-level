#!/usr/bin/env python3
"""Mark each first-convolution filter's strongest patch for five random level pairs."""

import argparse
from pathlib import Path
from pickle import UnpicklingError
import random
import sys
from tempfile import TemporaryDirectory

import numpy as np
import torch
from torch import nn

HERE = Path(__file__).resolve().parent
TRAINING = HERE.parents[1] / "model-training"
sys.path[:0] = [str(TRAINING), str(TRAINING / "concat-latent-space"), str(HERE.parent)]

from data import INPUT_SHAPE
from generate_levels import DEFAULT_DATASET, restore_model
from level_inputs import results_path
from ranked_pair_metrics import is_local_name, publish_results
from render import FilterMaximum, LevelObservation, save_pair_png


PAIR_COUNT = 5
DEFAULT_INPUT = DEFAULT_DATASET / "train_set"


def read_pair_ids(folder: Path) -> tuple[str, str]:
    ranking = folder / "ranking.txt"
    ids = ranking.read_text(encoding="utf-8").splitlines()
    if len(ids) != 2 or len(set(ids)) != 2 or not all(map(is_local_name, ids)):
        raise ValueError(f"Expected two distinct level IDs in {ranking}")
    return ids[0], ids[1]


def sample_pairs(dataset: Path, seed: int) -> list[tuple[Path, tuple[str, str]]]:
    pairs_by_ids = {}
    for ranking in sorted(dataset.glob("*/ranking.txt")):
        if ranking.is_file():
            folder = ranking.parent
            level_ids = read_pair_ids(folder)
            pairs_by_ids.setdefault(frozenset(level_ids), (folder, level_ids))
    if len(pairs_by_ids) < PAIR_COUNT:
        raise ValueError(f"Expected at least {PAIR_COUNT} distinct level pairs in {dataset}, found {len(pairs_by_ids)}")
    return random.Random(seed).sample(list(pairs_by_ids.values()), PAIR_COUNT)


@torch.inference_mode()
def observe_level(layer: nn.Conv2d, folder: Path, label: str, level_id: str) -> LevelObservation:
    path = folder / f"{level_id}.npy"
    encoding = np.load(path, allow_pickle=False)
    if not isinstance(encoding, np.ndarray) or encoding.shape != INPUT_SHAPE or encoding.dtype != np.uint8:
        raise ValueError(f"Expected a uint8 {INPUT_SHAPE} encoding in {path}")

    level = torch.from_numpy(encoding).unsqueeze(0).to(dtype=layer.weight.dtype)
    output = layer(level)[0]
    if not output.isfinite().all().item():
        raise ValueError(f"Non-finite first-convolution output for {path}")
    values, indices = output.flatten(start_dim=1).max(dim=1)
    maxima = []
    for channel, (value, index) in enumerate(zip(values.tolist(), indices.tolist(), strict=True)):
        row, column = divmod(index, output.shape[-1])
        input_rows, input_columns = (
            tuple(position * stride - padding + offset * dilation for offset in range(size))
            for position, stride, padding, dilation, size in zip(
                (row, column), layer.stride, layer.padding, layer.dilation, layer.kernel_size, strict=True
            )
        )
        maxima.append(FilterMaximum(
            channel=channel, row=row, column=column, value=value,
            input_rows=input_rows, input_columns=input_columns,
        ))
    return LevelObservation(label=label, level_id=level_id, encoding=encoding, maxima=tuple(maxima))


def write_observations(checkpoint_path: Path, dataset: Path, output: Path, seed: int) -> list[str]:
    pairs = sample_pairs(dataset, seed)
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    model = restore_model(checkpoint, torch.device("cpu"))
    layer = model.encoder_convs[0]
    if not isinstance(layer, nn.Conv2d) or layer.padding_mode != "zeros" or isinstance(layer.padding, str):
        raise ValueError("Expected the encoder to start with a Conv2d layer with numeric zero padding")

    output.mkdir(parents=True, exist_ok=True)
    names = tuple(f"pair_{index:02d}.png" for index in range(1, PAIR_COUNT + 1))
    with TemporaryDirectory(prefix=".cnn-observe-", dir=output) as temporary:
        staging = Path(temporary)
        for name, (folder, level_ids) in zip(names, pairs, strict=True):
            observations = [observe_level(layer, folder, label, level_id)
                            for label, level_id in zip(("A", "B"), level_ids, strict=True)]
            save_pair_png(staging / name, observations, checkpoint["channels"], checkpoint_path.name)
        publish_results(staging, output, names)
    return [folder.name for folder, _ in pairs]


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path, help="Path to one saved .pt model checkpoint")
    parser.add_argument("--dataset", type=Path, default=DEFAULT_INPUT,
                        help="Folder containing level pair folders (defaults to the preprocessed train_set)")
    parser.add_argument("--output-name", help="Folder path relative to results/ (defaults to checkpoint stem and path hash)")
    parser.add_argument("--seed", type=int, help="Repeat the sampling with a specific integer seed")
    args = parser.parse_args(argv)
    checkpoint = args.checkpoint.resolve()
    dataset = args.dataset.resolve()
    if not checkpoint.is_file():
        parser.error(f"Checkpoint file does not exist: {checkpoint}")
    if not dataset.is_dir():
        parser.error(f"Dataset folder does not exist: {dataset}")

    seed = args.seed if args.seed is not None else random.SystemRandom().getrandbits(32)
    try:
        output = results_path(HERE, checkpoint, args.output_name)
        if (HERE / "results").is_symlink():
            raise ValueError("The evaluator's results/ folder must not be a symbolic link")
        torch.set_num_threads(4)
        pairs = write_observations(checkpoint, dataset, output, seed)
    except (OSError, ValueError, KeyError, TypeError, RuntimeError, UnpicklingError, EOFError) as error:
        parser.exit(1, f"Could not observe {checkpoint}: {error}\n")

    print(f"Sampling seed: {seed}")
    for index, pair in enumerate(pairs, start=1):
        print(f"pair_{index:02d}.png  {pair}")
    print(f"Results saved in {output}")


if __name__ == "__main__":
    main()
