"""Generate unranked levels from one saved model checkpoint."""

from __future__ import annotations

import argparse
import fcntl
from hashlib import sha256
import json
import os
from pathlib import Path, PureWindowsPath
import sys
import tempfile

import torch

HERE = Path(__file__).resolve().parent
PROJECT_ROOT = HERE.parent
RESULTS = HERE / "results"
TRAINING = PROJECT_ROOT / "model-training"
sys.path[:0] = [str(TRAINING), str(TRAINING / "concat-latent-space")]

from generate_levels import resolve_device, restore_model, save_checkpoint_samples


def publish_results(staging: Path, destination: Path, checkpoint_reference: str) -> None:
    """Serialize publication and restore previous results if the final move fails."""
    previous = staging / "previous"
    results_fd = os.open(RESULTS, os.O_RDONLY)
    try:
        fcntl.flock(results_fd, fcntl.LOCK_EX)
        folder = destination
        while folder != RESULTS:
            if folder.is_symlink():
                raise ValueError(f"Cannot replace a symbolic link: {folder}")
            if folder != destination and (folder / "samples.json").is_file():
                raise ValueError(f"Cannot write inside another generated output: {folder}")
            folder = folder.parent
        destination.parent.mkdir(parents=True, exist_ok=True)
        try:
            if destination.exists():
                manifest = json.loads((destination / "samples.json").read_text(encoding="utf-8"))
                if manifest.get("split") != "generated" or manifest.get("checkpoint") != checkpoint_reference:
                    raise ValueError(f"Results belong to another checkpoint: {destination}")
                destination.replace(previous)
            (staging / "generated").replace(destination)
        except BaseException:
            if previous.exists() and not destination.exists():
                previous.replace(destination)
            raise
    finally:
        os.close(results_fd)


def generate(checkpoint_path: Path, count: int, device: torch.device, *,
             output_name: str | None = None) -> Path:
    """Load one checkpoint and publish its numbered levels under results/."""
    if output_name is not None:
        relative_path = Path(output_name)
        if (
            not relative_path.parts
            or relative_path.anchor
            or PureWindowsPath(output_name).is_absolute()
            or ".." in relative_path.parts
            or "\\" in output_name
            or "\0" in output_name
        ):
            raise ValueError("--output-name must be a relative folder path inside results/ without '..' components")

    checkpoint_path = checkpoint_path.resolve()
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    model = restore_model(checkpoint, device)
    reference = (checkpoint_path.relative_to(PROJECT_ROOT)
                 if checkpoint_path.is_relative_to(PROJECT_ROOT) else checkpoint_path).as_posix()
    if output_name is None:
        checkpoint_id = sha256(reference.encode("utf-8")).hexdigest()[:12]
        output_name = f"{checkpoint_path.stem}-{checkpoint_id}"
    destination = RESULTS / output_name

    RESULTS.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".generate-", dir=RESULTS) as temporary:
        staging = Path(temporary)
        save_checkpoint_samples(
            model, checkpoint, staging / "generated", device, reference,
            count=count, include_comparison=False,
        )
        publish_results(staging, destination, reference)
    return destination


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True, help="Path to a saved model checkpoint")
    parser.add_argument("--count", type=int, required=True, help="Number of levels to generate")
    parser.add_argument("--output-name",
                        help="Folder path relative to results/ (defaults to checkpoint stem and path hash)")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda", "mps"), default="auto")
    args = parser.parse_args(argv)
    if args.count < 1:
        parser.error("--count must be a positive integer")
    if not args.checkpoint.is_file():
        parser.error(f"Checkpoint file does not exist: {args.checkpoint}")

    try:
        device = resolve_device(args.device)
        torch.set_num_threads(4)
        destination = generate(args.checkpoint, args.count, device, output_name=args.output_name)
    except Exception as error:
        parser.exit(1, f"Could not generate levels from {args.checkpoint}: {error}\n")
    print(f"Generated {args.count} levels on {device} in {destination}")


if __name__ == "__main__":
    main()
