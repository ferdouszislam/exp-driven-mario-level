"""Calculate A* playability for all generated Mario levels from one epoch."""

import argparse
import csv
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

from level_inputs import REPO_ROOT, Sample, read_epoch_samples, read_tiles, results_path


JAR = (REPO_ROOT / "datasets/fun-study-dataset-analysis/Mario-Fun-Study"
       / "smb/Mario-AI-Framework.jar")
DEFAULT_JAVA = Path.home() / (
    ".vscode/extensions/redhat.java-1.58.0-darwin-arm64/jre/"
    "25.0.4.1-macosx-aarch64/bin/java"
)
IN_GAME_SECONDS = 60
BUFFER_COLUMNS = 8
TILE_PIXELS = 16
STATUSES = {"WIN", "LOSE", "TIME_OUT"}
FIELDS = (
    "epoch",
    "sample",
    "status",
    "cleared",
    "engine_completion",
    "farthest_x_px",
    "generated_progress",
)


def padded_level(tiles: np.ndarray) -> str:
    """Give Mario a flat start and finish around the generated tiles."""
    rows = []
    for row_index, row in enumerate(tiles):
        pad = ("X" if row_index >= len(tiles) - 2 else "-") * BUFFER_COLUMNS
        left, right = pad, pad
        if row_index == len(tiles) - 3:
            left = "M" + pad[1:]
            right = pad[:-1] + "F"
        rows.append(left + "".join(row) + right)
    return "\n".join(rows) + "\n"


def run_games(samples: list[Sample], java: str) -> list[dict]:
    with TemporaryDirectory(prefix="mario-astar-") as temp:
        level_dir = Path(temp)
        widths = []
        for index, sample in enumerate(samples, start=1):
            tiles = read_tiles(sample)
            widths.append(tiles.shape[1])
            path = level_dir / f"{index:09d}.lvl"
            path.write_text(padded_level(tiles), encoding="ascii")

        command = [
            java, "-Djava.awt.headless=true", "-Xmx512m", "-cp", str(JAR),
            str(HERE / "EvaluateLevels.java"), str(level_dir), str(IN_GAME_SECONDS),
        ]
        rows = []
        print(f"Playing {len(samples)} levels with Robin Baumgarten's A* agent.", flush=True)
        with subprocess.Popen(command, stdout=subprocess.PIPE, text=True) as process:
            try:
                for line in process.stdout:
                    index = len(rows)
                    expected_file = f"{index + 1:09d}.lvl"
                    level_file, status, completion, farthest = line.rstrip("\n").split("\t")
                    if index >= len(samples) or level_file != expected_file or status not in STATUSES:
                        raise RuntimeError(f"Unexpected simulator result: {line.strip()}")

                    sample = samples[index]
                    farthest_x = float(farthest)
                    generated_columns = farthest_x / TILE_PIXELS - BUFFER_COLUMNS
                    progress = min(1.0, max(0.0, generated_columns / widths[index]))
                    rows.append({
                        "epoch": sample.epoch,
                        "sample": sample.relative_path,
                        "status": status,
                        "cleared": int(status == "WIN"),
                        "engine_completion": float(completion),
                        "farthest_x_px": farthest_x,
                        "generated_progress": progress,
                    })
                    print(f"[{len(rows)}/{len(samples)}] {sample.relative_path} {status}", flush=True)

                if process.wait() != 0:
                    raise RuntimeError(
                        "Java simulation failed. See the Java error above and check that --java "
                        "points to a Java 11 or newer JDK."
                    )
                if len(rows) != len(samples):
                    raise RuntimeError(f"Simulator returned {len(rows)} of {len(samples)} outcomes.")
            finally:
                if process.poll() is None:
                    process.kill()
    return rows


def summarize(rows: list[dict]) -> dict:
    wins = sum(row["status"] == "WIN" for row in rows)
    return {
        "levels": len(rows),
        "wins": wins,
        "losses": sum(row["status"] == "LOSE" for row in rows),
        "timeouts": sum(row["status"] == "TIME_OUT" for row in rows),
        "playability": wins / len(rows),
        "playability_percent": 100.0 * wins / len(rows),
    }


def write_results(output: Path, epoch_dir: Path, rows: list[dict], overall: dict) -> None:
    input_label = epoch_dir.relative_to(REPO_ROOT) if epoch_dir.is_relative_to(REPO_ROOT) else epoch_dir
    summary = {
        "input_dir": input_label.as_posix(),
        "epoch": epoch_dir.name,
        "agent": "agents.robinBaumgarten.Agent",
        "in_game_seconds": IN_GAME_SECONDS,
        "mario_start_mode": "small",
        "flat_columns_each_end": BUFFER_COLUMNS,
        "overall": overall,
    }

    output.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".playability-", dir=output) as temp:
        staging = Path(temp)
        with (staging / "playability.csv").open("w", newline="", encoding="utf-8") as file:
            writer = csv.DictWriter(file, fieldnames=FIELDS)
            writer.writeheader()
            writer.writerows(rows)
        (staging / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
        for filename in ("playability.csv", "summary.json"):
            (staging / filename).replace(output / filename)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("epoch_dir", type=Path, help="One generated epoch directory, such as generated/epoch_085")
    parser.add_argument("--output-name",
                        help="Folder path relative to results/ (defaults to input folder name and path hash)")
    parser.add_argument("--java", help="Override the default Java 11+ executable")
    args = parser.parse_args()

    try:
        epoch_dir = args.epoch_dir.resolve()
        output = results_path(HERE, epoch_dir, args.output_name)
        samples = read_epoch_samples(epoch_dir)
        java_home = os.environ.get("JAVA_HOME")
        java_command = args.java or (str(Path(java_home) / "bin/java") if java_home else None)
        java = (
            shutil.which(java_command) if java_command
            else shutil.which(DEFAULT_JAVA) or shutil.which("java")
        )
        if java is None:
            raise RuntimeError(f"Java executable not found: {java_command or 'java'}. Set JAVA_HOME or --java.")
        if not JAR.is_file():
            raise RuntimeError(f"Mario-Fun-Study JAR not found: {JAR}")
        rows = run_games(samples, java)
        overall = summarize(rows)
        write_results(output, epoch_dir, rows, overall)
    except (OSError, ValueError, RuntimeError) as error:
        parser.exit(1, f"Playability evaluation failed: {error}\n")

    print(f"{overall['wins']}/{overall['levels']} cleared "
          f"({overall['playability_percent']:.1f}% playability). Results saved in {output}")


if __name__ == "__main__":
    main()
