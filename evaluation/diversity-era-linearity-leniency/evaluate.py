#!/usr/bin/env python3
"""Score generated Mario levels from one epoch and plot their expressive range."""

from __future__ import annotations

import argparse
import csv
from dataclasses import asdict, dataclass
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from level_inputs import read_epoch_samples, read_tiles, results_path


SCRIPT_DIR = Path(__file__).resolve().parent
CSV_NAME = "linearity_leniency.csv"
PLOT_NAME = "linearity_leniency.png"
TERRAIN_TILES = tuple("X#%tT")


@dataclass(frozen=True)
class LevelScores:
    width_columns: int
    terrain_columns: int
    linearity: float | None
    leniency: float
    mushroom_blocks: int
    enemy_tiles: int
    flower_pipes: int
    gap_columns: int


def count_flower_pipes(tiles: np.ndarray) -> int:
    """Count flower-pipe heads with the same grouping as the project renderer."""
    pipe = np.isin(tiles, ("t", "T"))
    visited = np.zeros_like(pipe)
    height, width = tiles.shape
    count = 0
    for row, column in np.argwhere(pipe):
        if visited[row, column]:
            continue
        columns = [column]
        right = column + 1
        if right < width and pipe[row, right] and not visited[row, right]:
            columns.append(right)
        if any(tiles[row, head_column] == "T" for head_column in columns):
            count += 1
        for pipe_column in columns:
            current_row = row
            while (current_row < height and pipe[current_row, pipe_column]
                   and not visited[current_row, pipe_column]):
                visited[current_row, pipe_column] = True
                current_row += 1
    return count


def score_level(tiles: np.ndarray) -> LevelScores:
    terrain = np.isin(tiles, TERRAIN_TILES)
    columns = np.flatnonzero(terrain.any(axis=0))
    linearity = None
    if columns.size >= 3:
        heights = tiles.shape[0] - 1 - terrain[:, columns].argmax(axis=0)
        centered_columns = columns - columns.mean()
        centered_heights = heights - heights.mean()
        slope = (centered_columns @ centered_heights) / (centered_columns @ centered_columns)
        residuals = centered_heights - slope * centered_columns
        mean_error = float(np.abs(residuals).mean())
        linearity = -mean_error if mean_error else 0.0

    mushrooms = int(np.count_nonzero(np.isin(tiles, ("@", "U"))))
    enemies = int(np.count_nonzero(np.isin(tiles, tuple("gkrKRy"))))
    flower_pipes = count_flower_pipes(tiles)
    ground = np.isin(tiles[-2:], ("X", "#")).any(axis=0)
    gap_columns = int(np.count_nonzero(~ground))
    leniency = mushrooms - enemies - 0.5 * flower_pipes - 0.5 * gap_columns
    return LevelScores(tiles.shape[1], int(columns.size), linearity, leniency,
                       mushrooms, enemies, flower_pipes, gap_columns)


def write_csv(path: Path, rows: list[dict]) -> None:
    with path.open("w", encoding="utf-8", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def write_plot(path: Path, rows: list[dict], epoch: str, plot_range: list[float] | None) -> int:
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

    axes.set_title(
        "Expressive range of generated levels\n"
        f"{epoch} · "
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
    parser.add_argument("epoch_dir", type=Path, help="One generated epoch directory, such as generated/epoch_085")
    parser.add_argument("--output-name",
                        help="Folder path relative to results/ (defaults to input folder name and path hash)")
    parser.add_argument("--plot-range", nargs=4, type=float,
                        metavar=("LINEARITY_MIN", "LINEARITY_MAX", "LENIENCY_MIN", "LENIENCY_MAX"),
                        help="Use common x and y limits and histogram bins across runs")
    args = parser.parse_args()
    if args.plot_range is not None:
        x_min, x_max, y_min, y_max = args.plot_range
        if not np.isfinite(args.plot_range).all() or x_min >= x_max or y_min >= y_max:
            parser.error("--plot-range requires finite endpoints with each minimum below its maximum")

    try:
        epoch_dir = args.epoch_dir.resolve()
        output_dir = results_path(SCRIPT_DIR, epoch_dir, args.output_name)
        samples = read_epoch_samples(epoch_dir)
        rows = []
        for sample in samples:
            scores = score_level(read_tiles(sample))
            rows.append({
                "epoch": sample.epoch,
                "sample": sample.relative_path,
                "linearity_status": "defined" if scores.linearity is not None else "insufficient_terrain",
                **asdict(scores),
            })
        output_dir.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(prefix=".era-", dir=output_dir) as staging:
            csv_path = Path(staging) / CSV_NAME
            plot_path = Path(staging) / PLOT_NAME
            write_csv(csv_path, rows)
            missing = write_plot(plot_path, rows, epoch_dir.name, args.plot_range)
            csv_path.replace(output_dir / CSV_NAME)
            plot_path.replace(output_dir / PLOT_NAME)
    except (OSError, ValueError) as exc:
        parser.exit(1, f"Evaluation failed: {exc}\n")

    print(f"Scored {len(rows)} levels in {epoch_dir.name} ({missing} undefined linearity).")
    print(f"CSV: {output_dir / CSV_NAME}")
    print(f"Figure: {output_dir / PLOT_NAME}")


if __name__ == "__main__":
    main()
