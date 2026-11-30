#!/usr/bin/env python3
"""Score generated Mario levels from one or more folders and plot their expressive range."""

from __future__ import annotations

import argparse
import csv
from dataclasses import asdict
from hashlib import sha256
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from level_inputs import REPO_ROOT, read_epoch_samples, read_tiles, results_path
from terrain_metrics import score_level


SCRIPT_DIR = Path(__file__).resolve().parent
CSV_NAME = "linearity_leniency.csv"
PLOT_NAME = "linearity_leniency.png"


def write_csv(path: Path, rows: list[dict]) -> None:
    with path.open("w", encoding="utf-8", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def write_plot(
    path: Path, rows: list[dict], input_label: str, plot_range: list[float] | None, *, combined: bool = False
) -> int:
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure
    from matplotlib.ticker import MaxNLocator

    x = [row["linearity"] for row in rows if row["linearity"] is not None]
    y = [row["leniency"] for row in rows if row["linearity"] is not None]
    missing = len(rows) - len(x)
    bounds = None
    if plot_range is not None:
        x_min, x_max, y_min, y_max = plot_range
        bounds = ((x_min, x_max), (y_min, y_max))
        if x and (min(x) < x_min or max(x) > x_max or min(y) < y_min or max(y) > y_max):
            raise ValueError("The plot range would omit level scores. "
                             f"Observed linearity spans {min(x):.6g} to {max(x):.6g} "
                             f"and leniency spans {min(y):.6g} to {max(y):.6g}.")

    figure = Figure(figsize=(8, 5), layout="constrained")
    FigureCanvasAgg(figure)
    axes = figure.subplots()
    if len(x) > 50:
        *_, density = axes.hist2d(x, y, bins=20, range=bounds, cmin=1, cmap="viridis")
        figure.colorbar(density, ax=axes, label="Generated levels per bin",
                        ticks=MaxNLocator(integer=True))
    elif x:
        axes.scatter(x, y, color="#216c99", alpha=0.75, s=35)
    else:
        axes.text(0.5, 0.5, "No levels with a defined linearity score",
                  transform=axes.transAxes, ha="center", va="center")

    title_separator = "\n" if combined else " · "
    axes.set_title(
        "Expressive range of generated levels\n"
        f"{input_label}{title_separator}"
        f"{len(x)} of {len(rows)} levels plotted · {missing} undefined linearity"
    )
    axes.set_xlabel("Linearity (negative mean absolute error in tiles)")
    axes.set_ylabel("Leniency (raw weighted score)")
    if bounds is not None:
        axes.set_xlim(bounds[0])
        axes.set_ylim(bounds[1])
    axes.set_axisbelow(True)
    axes.grid(alpha=0.2)
    figure.savefig(path, dpi=160)
    return missing


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input_dirs", nargs="+", type=Path, metavar="input_dir",
                        help="Generated epoch or split folders to pool into one ERA")
    parser.add_argument("--output-name",
                        help="Folder path relative to results/ (defaults to a name based on the input paths)")
    parser.add_argument("--plot-range", nargs=4, type=float,
                        metavar=("LINEARITY_MIN", "LINEARITY_MAX", "LENIENCY_MIN", "LENIENCY_MAX"),
                        help="Use common x and y limits and histogram bins across runs")
    args = parser.parse_args()
    if args.plot_range is not None:
        x_min, x_max, y_min, y_max = args.plot_range
        if not np.isfinite(args.plot_range).all() or x_min >= x_max or y_min >= y_max:
            parser.error("--plot-range requires finite endpoints with each minimum below its maximum")

    try:
        input_dirs = [path.resolve() for path in args.input_dirs]
        if len(set(input_dirs)) != len(input_dirs):
            raise ValueError("Input folders must be distinct.")

        combined = len(input_dirs) > 1
        source_folders = [
            path.relative_to(REPO_ROOT).as_posix() if path.is_relative_to(REPO_ROOT) else path.as_posix()
            for path in input_dirs
        ]
        output_name = args.output_name
        if combined and output_name is None:
            paths_json = json.dumps(sorted(source_folders))
            input_id = sha256(paths_json.encode("utf-8")).hexdigest()[:12]
            output_name = f"combined-{input_id}"
        output_dir = results_path(SCRIPT_DIR, input_dirs[0], output_name)

        input_label = input_dirs[0].name
        if combined:
            input_label = f"Combined from {len(input_dirs)} folders"
            if len(input_dirs) == 2 and input_dirs[0].parent == input_dirs[1].parent:
                split_names = " + ".join(path.name for path in input_dirs)
                input_label = f"{input_dirs[0].parent.name} · {split_names}"

        rows = []
        for input_dir, source_folder in zip(input_dirs, source_folders):
            for sample in read_epoch_samples(input_dir):
                scores = score_level(read_tiles(sample))
                row = {
                    "epoch": sample.epoch,
                    "sample": sample.relative_path,
                    "linearity_status": "defined" if scores.linearity is not None else "insufficient_terrain",
                    **asdict(scores),
                }
                if combined:
                    row["input_folder"] = source_folder
                rows.append(row)
        output_dir.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(prefix=".era-", dir=output_dir) as staging:
            csv_path = Path(staging) / CSV_NAME
            plot_path = Path(staging) / PLOT_NAME
            write_csv(csv_path, rows)
            missing = write_plot(plot_path, rows, input_label, args.plot_range, combined=combined)
            csv_path.replace(output_dir / CSV_NAME)
            plot_path.replace(output_dir / PLOT_NAME)
    except (OSError, ValueError) as exc:
        parser.exit(1, f"Evaluation failed: {exc}\n")

    scope = f"across {len(input_dirs)} folders" if combined else f"in {input_dirs[0].name}"
    print(f"Scored {len(rows)} levels {scope} ({missing} undefined linearity).")
    print(f"CSV: {output_dir / CSV_NAME}")
    print(f"Figure: {output_dir / PLOT_NAME}")


if __name__ == "__main__":
    main()
