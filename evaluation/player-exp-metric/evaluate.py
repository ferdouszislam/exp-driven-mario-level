#!/usr/bin/env python3
"""Compare player experience metrics between A and A-prime in one ranked split."""

import argparse
import csv
import fcntl
import json
import os
from pathlib import Path
from shutil import copyfile
from statistics import StatisticsError, correlation
import sys
from tempfile import TemporaryDirectory

import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR.parent))

from level_inputs import REPO_ROOT, read_level_grids, results_path
from terrain_metrics import score_level


METRICS = ("linearity", "leniency", "player_y_mean", "player_y_std")
CSV_FIELDS = ("instance_id", "a_encoding", "a_prime_encoding") + tuple(
    f"{side}_{metric}" for side in ("a", "a_prime") for metric in METRICS
)
CSV_NAME = "pair_metrics.csv"
SUMMARY_NAME = "summary.json"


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


def pearson_summary(rows: list[dict], metric: str) -> dict:
    complete_pairs = []
    for row in rows:
        a_value, a_prime_value = row[f"a_{metric}"], row[f"a_prime_{metric}"]
        if a_value is not None and a_prime_value is not None:
            complete_pairs.append((a_value, a_prime_value))

    result = {"pearson_r": None, "pair_count": len(complete_pairs), "status": "insufficient_pairs"}
    if len(complete_pairs) >= 2:
        a_values, a_prime_values = zip(*complete_pairs)
        try:
            result["pearson_r"] = correlation(a_values, a_prime_values)
            result["status"] = "defined"
        except StatisticsError:
            result["status"] = "constant_values"
    return result


def write_results(output_dir: Path, rows: list[dict], summary: dict) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".player-exp-", dir=output_dir) as temporary:
        staging = Path(temporary)
        with (staging / CSV_NAME).open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=CSV_FIELDS, lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
        (staging / SUMMARY_NAME).write_text(
            json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8"
        )
        publish_results(staging, output_dir)


def publish_results(staging: Path, output_dir: Path) -> None:
    """Serialize writes to one output folder and restore its files if either write fails."""
    directory_fd = os.open(output_dir, os.O_RDONLY)
    try:
        fcntl.flock(directory_fd, fcntl.LOCK_EX)
        names = (CSV_NAME, SUMMARY_NAME)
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


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("split_dir", type=Path, help="One split folder from the three-level-collections output")
    parser.add_argument("--output-name",
                        help="Folder path relative to results/ (defaults to input folder name and path hash)")
    args = parser.parse_args()

    try:
        split_dir = args.split_dir.resolve()
        output_dir = results_path(SCRIPT_DIR, split_dir, args.output_name)
        manifest_path = split_dir / "samples.json"
        if not manifest_path.is_file():
            raise ValueError(f"Expected one ranked three-level collection split with samples.json: {split_dir}")
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if (not isinstance(manifest, dict) or manifest.get("generation") != "ranked"
                or not manifest.get("split") or manifest["split"] == "generated"):
            raise ValueError(f"Expected a ranked three-level collection manifest: {manifest_path}")

        rows = score_pairs(split_dir, manifest)
        correlations = {metric: pearson_summary(rows, metric) for metric in METRICS}
        input_reference = split_dir.relative_to(REPO_ROOT) if split_dir.is_relative_to(REPO_ROOT) else split_dir
        failed_count = manifest.get("failed_sample_count", 0)
        write_results(output_dir, rows, {
            "input_dir": input_reference.as_posix(),
            "checkpoint": manifest.get("checkpoint"),
            "split": manifest["split"],
            "pair_count": len(rows),
            "failed_sample_count": failed_count,
            "pearson_correlations": correlations,
        })
    except (OSError, ValueError) as error:
        parser.exit(1, f"Player experience evaluation failed: {error}\n")

    print(f"Scored {len(rows)} A/A-prime pairs in {split_dir.name} ({failed_count} generation failures).")
    for metric, result in correlations.items():
        value = result["pearson_r"]
        display = f"{value:.6f}" if value is not None else f"undefined ({result['status']})"
        print(f"{metric}: Pearson r = {display} ({result['pair_count']} pairs)")
    print(f"Results saved in {output_dir}")


if __name__ == "__main__":
    main()
