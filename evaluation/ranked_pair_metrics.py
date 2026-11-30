"""Read, score, and save ranked comparison data for player experience evaluations."""

import csv
import fcntl
import json
import os
from pathlib import Path
from shutil import copyfile

import numpy as np

from level_inputs import REPO_ROOT, read_level_grids
from terrain_metrics import score_level


METRICS = ("linearity", "leniency", "player_y_mean", "player_y_std")
CSV_FIELDS = ("instance_id", "a_encoding", "a_prime_encoding") + tuple(
    f"{side}_{metric}" for side in ("a", "a_prime") for metric in METRICS
)


def is_local_name(name: object) -> bool:
    return (isinstance(name, str) and bool(name) and name not in (".", "..")
            and Path(name).name == name and "\\" not in name and "\0" not in name)


def score_level_metrics(path: Path, channels: Path) -> dict[str, float | None]:
    tiles, path_mask = read_level_grids(path, channels)
    scores = score_level(tiles)
    y_rows = np.nonzero(path_mask)[0]
    return {
        "linearity": scores.linearity,
        "leniency": scores.leniency,
        "player_y_mean": float(y_rows.mean()) if y_rows.size else None,
        "player_y_std": float(y_rows.std()) if y_rows.size else None,
    }


def score_pairs(split_dir: Path, manifest: dict) -> list[dict]:
    samples = manifest.get("samples")
    if not isinstance(samples, list) or manifest.get("sample_count", len(samples)) != len(samples):
        raise ValueError(f"Invalid samples list or sample count in {split_dir / 'samples.json'}")

    channels_name = manifest.get("channels_metadata", "channels.json")
    if not is_local_name(channels_name):
        raise ValueError(f"Invalid channel codebook filename in {split_dir / 'samples.json'}")
    channels = split_dir / channels_name
    if not channels.is_file():
        raise ValueError(f"Missing channel codebook: {channels}")

    rows = []
    seen = set()
    for sample in samples:
        instance_id = sample.get("instance_id") if isinstance(sample, dict) else None
        if not is_local_name(instance_id) or instance_id in seen:
            raise ValueError(f"Invalid or duplicate comparison ID in {split_dir / 'samples.json'}: {instance_id!r}")
        seen.add(instance_id)
        a_encoding = f"{instance_id}/A.npy"
        a_prime_encoding = f"{instance_id}/A_prime_generated.npy"
        if sample.get("generated_encoding") != a_prime_encoding:
            raise ValueError(f"Expected generated encoding {a_prime_encoding} in {split_dir / 'samples.json'}")
        row = {"instance_id": instance_id, "a_encoding": a_encoding, "a_prime_encoding": a_prime_encoding}
        for side, filename in (("a", a_encoding), ("a_prime", a_prime_encoding)):
            scores = score_level_metrics(split_dir / filename, channels)
            row.update({f"{side}_{metric}": value for metric, value in scores.items()})
        rows.append(row)
    return rows


def read_ranked_scores(split_dir: Path) -> tuple[list[dict], dict]:
    """Return metric rows and their provenance for one three-level collection split."""
    split_dir = split_dir.resolve()
    manifest_path = split_dir / "samples.json"
    if not manifest_path.is_file():
        raise ValueError(f"Expected one ranked three-level collection split with samples.json: {split_dir}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if (not isinstance(manifest, dict) or manifest.get("generation") != "ranked"
            or not manifest.get("split") or manifest["split"] == "generated"):
        raise ValueError(f"Expected a ranked three-level collection manifest: {manifest_path}")

    rows = score_pairs(split_dir, manifest)
    input_reference = split_dir.relative_to(REPO_ROOT) if split_dir.is_relative_to(REPO_ROOT) else split_dir
    metadata = {
        "input_dir": input_reference.as_posix(),
        "checkpoint": manifest.get("checkpoint"),
        "split": manifest["split"],
        "pair_count": len(rows),
        "failed_sample_count": manifest.get("failed_sample_count", 0),
    }
    return rows, metadata


def write_pair_csv(path: Path, rows: list[dict]) -> None:
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=CSV_FIELDS, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def publish_results(staging: Path, output_dir: Path, names: tuple[str, ...]) -> None:
    """Serialize writes to one output folder and restore its files if a write fails."""
    directory_fd = os.open(output_dir, os.O_RDONLY)
    try:
        fcntl.flock(directory_fd, fcntl.LOCK_EX)
        previous = staging / "previous"
        previous.mkdir()
        for name in names:
            target = output_dir / name
            if target.is_symlink() or (target.exists() and not target.is_file()):
                raise ValueError(f"Cannot replace results at {target}")
            if target.exists():
                copyfile(target, previous / name)

        installed = []
        try:
            for name in names:
                (staging / name).replace(output_dir / name)
                installed.append(name)
        except BaseException:
            for name in reversed(installed):
                backup = previous / name
                if backup.exists():
                    backup.replace(output_dir / name)
                else:
                    (output_dir / name).unlink()
            raise
    finally:
        os.close(directory_fd)
