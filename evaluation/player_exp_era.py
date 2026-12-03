"""Plot expressive ranges for the levels in one ranked collection split."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.ticker import MaxNLocator

from level_inputs import results_path
from ranked_pair_metrics import publish_results, read_ranked_scores, write_pair_csv


CSV_NAME = "pair_metrics.csv"
SUMMARY_NAME = "summary.json"
BIN_COUNT = 20
PAIR_LABELS = {"a": "A · Source", "a_prime": "A-prime · Generated"}
METRIC_LABELS = {
    "linearity": "Linearity (negative mean absolute error, tiles)",
    "leniency": "Leniency (raw weighted score)",
    "player_y_mean": "Player y-position mean (tile row)",
    "player_y_std": "Player y-position standard deviation (tiles)",
}
PLOTS = {
    "linearity_leniency": ("linearity", "leniency"),
    "player_y_mean_std": ("player_y_mean", "player_y_std"),
}


def plot_points(rows: list[dict], side: str, x_metric: str, y_metric: str) -> np.ndarray:
    x_key, y_key = f"{side}_{x_metric}", f"{side}_{y_metric}"
    points = [(row[x_key], row[y_key]) for row in rows
              if row[x_key] is not None and row[y_key] is not None]
    return np.asarray(points, dtype=float).reshape(-1, 2)


def write_plot(path: Path, rows: list[dict], split: str, x_metric: str, y_metric: str,
               labels: dict[str, str]) -> dict:
    points = {side: plot_points(rows, side, x_metric, y_metric) for side in labels}
    pooled_points = np.concatenate(tuple(points.values()))
    x_edges = np.histogram_bin_edges(pooled_points[:, 0], bins=BIN_COUNT)
    y_edges = np.histogram_bin_edges(pooled_points[:, 1], bins=BIN_COUNT)
    histograms = {
        side: np.histogram2d(series[:, 0], series[:, 1], bins=(x_edges, y_edges))[0]
        for side, series in points.items()
    }
    max_count = max(1, *(int(histogram.max()) for histogram in histograms.values()))

    figure = Figure(figsize=(5.5 * len(labels), 4.8), layout="constrained")
    FigureCanvasAgg(figure)
    panels = figure.subplots(1, len(labels), sharex=True, sharey=True)
    panels[0].set_ylabel(METRIC_LABELS[y_metric])
    for axes, (side, title) in zip(panels, labels.items()):
        series = points[side]
        counts = np.ma.masked_equal(histograms[side].T, 0)
        density = axes.pcolormesh(x_edges, y_edges, counts, cmap="viridis",
                                  vmin=0.5, vmax=max_count + 0.5)
        axes.set_title(f"{title} · {len(series)} of {len(rows)} levels")
        axes.set_xlabel(METRIC_LABELS[x_metric])
        if not len(series):
            axes.text(0.5, 0.5, "No levels with both metrics defined",
                      transform=axes.transAxes, ha="center", va="center")
    figure.suptitle(f"Expressive range · {split}")
    ticks = [1] if max_count == 1 else MaxNLocator(integer=True)
    figure.colorbar(density, ax=panels, label="Levels per bin", ticks=ticks)
    figure.savefig(path, dpi=160)
    return {
        "x_metric": x_metric,
        "y_metric": y_metric,
        "bins_per_axis": BIN_COUNT,
        **{side: {"plotted_levels": len(series), "omitted_levels": len(rows) - len(series)}
           for side, series in points.items()},
    }


def write_results(output_dir: Path, rows: list[dict], metadata: dict, *, include_b: bool = False) -> None:
    labels = {**PAIR_LABELS, "b": "B · Reference"} if include_b else PAIR_LABELS
    output_dir.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".era-", dir=output_dir) as temporary:
        staging = Path(temporary)
        write_pair_csv(staging / CSV_NAME, rows, include_b=include_b)
        plots = {
            name: write_plot(staging / f"{name}.png", rows, metadata["split"], x_metric, y_metric, labels)
            for name, (x_metric, y_metric) in PLOTS.items()
        }
        summary = {**metadata, "plots": plots}
        (staging / SUMMARY_NAME).write_text(
            json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8"
        )
        publish_results(staging, output_dir, (CSV_NAME, SUMMARY_NAME, *(f"{name}.png" for name in PLOTS)))


def main(script_dir: Path, description: str | None, *, include_b: bool = False) -> None:
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("split_dir", type=Path, help="One split folder from the three-level-collections output")
    parser.add_argument("--output-name",
                        help="Folder path relative to results/ (defaults to input folder name and path hash)")
    args = parser.parse_args()

    try:
        split_dir = args.split_dir.resolve()
        output_dir = results_path(script_dir, split_dir, args.output_name)
        rows, metadata = read_ranked_scores(split_dir, include_b=include_b)
        write_results(output_dir, rows, metadata, include_b=include_b)
    except (OSError, ValueError) as error:
        parser.exit(1, f"Player experience ERA failed: {error}\n")

    level_counts = (f"{len(rows)} A levels, {len(rows)} A-prime levels, and {len(rows)} B levels" if include_b
                    else f"{len(rows)} A levels and {len(rows)} A-prime levels")
    print(f"Scored {level_counts} in {metadata['split']} "
          f"({metadata['failed_sample_count']} generation failures).")
    print(f"Results saved in {output_dir}")
