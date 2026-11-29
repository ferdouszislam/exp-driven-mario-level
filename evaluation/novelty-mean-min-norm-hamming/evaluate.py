"""Calculate the mean minimum normalized tile Hamming distance to training levels."""

import argparse
import csv
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

from level_inputs import (
    DATASET_DIR, REPO_ROOT, Sample, read_epoch_samples, read_tile_grid, read_tiles, results_path,
)


DEFAULT_DATASET = DATASET_DIR / "preprocessed_dataset"


def find_training_run(epoch_dir: Path) -> Path | None:
    """Find the saved split from either generator's checkpoint reference."""
    manifest_path = epoch_dir / "samples.json"
    if not manifest_path.is_file():
        return None
    reference = json.loads(manifest_path.read_text(encoding="utf-8")).get("checkpoint")
    if not isinstance(reference, str) or not reference:
        return None
    checkpoint = Path(reference)
    if checkpoint.parent.name != "checkpoints":
        return None
    if checkpoint.parent == Path("checkpoints"):
        # generate_levels.py records paths relative to the combination folder.
        if epoch_dir.parent.parent.name != "reconstructions":
            return None
        checkpoint = epoch_dir.parents[2] / checkpoint
    run_dir = (REPO_ROOT / checkpoint).parent.parent.parent
    return run_dir if (run_dir / "split.json").is_file() else None


def resolve_dataset(dataset: Path | None, run_dir: Path | None) -> Path:
    if dataset is not None:
        return dataset.resolve()
    if run_dir is not None:
        config_path = run_dir / "run_config.json"
        if config_path.is_file():
            saved_path = json.loads(config_path.read_text(encoding="utf-8")).get("dataset")
            if saved_path and (REPO_ROOT / saved_path).is_dir():
                return (REPO_ROOT / saved_path).resolve()
    return DEFAULT_DATASET.resolve()


def training_encodings(dataset: Path, split_file: Path | None) -> list[Path]:
    manifest_path = dataset / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    entries = [entry for entry in manifest["instances"] if entry["split"] == "train_set"]
    if split_file is not None:
        split = json.loads(split_file.read_text(encoding="utf-8"))
        ids = split.get("fitting_instance_ids")
        if not isinstance(ids, list) or not ids or any(not isinstance(key, str) for key in ids):
            raise ValueError(f"Expected fitting comparison IDs in {split_file}")
        fitting_ids = set(ids)
        entries = [entry for entry in entries if entry["instance_id"] in fitting_ids]
        missing = fitting_ids - {entry["instance_id"] for entry in entries}
        if missing:
            raise ValueError(f"Fitting comparison {min(missing)!r} is missing from train_set in {manifest_path}")

    paths = {Path(play["files"]["encoding"]) for entry in entries for play in entry["playthroughs"]}
    if not paths:
        raise ValueError(f"No training level encodings in {manifest_path}")
    for path in paths:
        if path.is_absolute() or not (dataset / path).resolve().is_relative_to(dataset / "train_set"):
            raise ValueError(f"Training encoding must be inside train_set: {path}")
    return sorted(paths, key=Path.as_posix)


def score_levels(samples: list[Sample], dataset: Path, encodings: list[Path]) -> list[dict]:
    channels = dataset / "channels.json"
    training = np.stack([read_tile_grid(dataset / path, channels) for path in encodings])

    rows = []
    for sample in samples:
        tiles = read_tiles(sample)
        mismatches = np.count_nonzero(training != tiles, axis=(1, 2))
        nearest = int(mismatches.argmin())
        minimum = int(mismatches[nearest])
        rows.append({
            "epoch": sample.epoch,
            "sample": sample.relative_path,
            "nearest_training_encoding": encodings[nearest].as_posix(),
            "mismatched_tiles": minimum,
            "tile_count": tiles.size,
            "min_normalized_hamming_distance": minimum / tiles.size,
        })
    return rows


def display_path(path: Path) -> str:
    return (path.relative_to(REPO_ROOT) if path.is_relative_to(REPO_ROOT) else path).as_posix()


def write_results(output: Path, rows: list[dict], summary: dict) -> None:
    output.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".novelty-", dir=output) as temp:
        staging = Path(temp)
        with (staging / "novelty.csv").open("w", encoding="utf-8", newline="") as file:
            writer = csv.DictWriter(file, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        (staging / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
        for filename in ("novelty.csv", "summary.json"):
            (staging / filename).replace(output / filename)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("epoch_dir", type=Path, help="One generated levels folder, such as generated/epoch_085")
    parser.add_argument("--output-name",
                        help="Folder path relative to results/ (defaults to input folder name and path hash)")
    parser.add_argument("--dataset", type=Path, help="Path to the preprocessed training dataset")
    parser.add_argument("--training-run", type=Path, help="Run folder containing split.json for detached samples")
    args = parser.parse_args()

    try:
        epoch_dir = args.epoch_dir.resolve()
        output = results_path(HERE, epoch_dir, args.output_name)
        samples = read_epoch_samples(epoch_dir)
        run_dir = args.training_run.resolve() if args.training_run is not None else find_training_run(epoch_dir)
        split_file = run_dir / "split.json" if run_dir is not None else None
        dataset = resolve_dataset(args.dataset, run_dir)
        encodings = training_encodings(dataset, split_file)
        rows = score_levels(samples, dataset, encodings)
        mean_distance = sum(row["mismatched_tiles"] for row in rows) / (len(rows) * rows[0]["tile_count"])
        summary = {
            "input_dir": display_path(epoch_dir),
            "epoch": epoch_dir.name,
            "dataset": display_path(dataset),
            "training_split_file": display_path(split_file) if split_file is not None else None,
            "overall": {
                "generated_levels": len(rows),
                "training_levels": len(encodings),
                "mean_min_normalized_hamming_distance": mean_distance,
            },
        }
        write_results(output, rows, summary)
    except (OSError, ValueError, KeyError, TypeError) as error:
        parser.exit(1, f"Novelty evaluation failed: {error}\n")

    print(f"Mean minimum normalized Hamming distance: {mean_distance:.6f} "
          f"({len(rows)} generated levels, {len(encodings)} training encodings).")
    print(f"Results saved in {output}")


if __name__ == "__main__":
    main()
