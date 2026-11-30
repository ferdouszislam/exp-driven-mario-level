#!/usr/bin/env python3
"""Compare saved player experience correlations across train, validation, and test."""

from pathlib import Path
import sys

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR.parent))

from split_charts import read_split_summaries, run_analysis


METRICS = ("linearity", "leniency", "player_y_mean", "player_y_std")


def load_metrics(model_dir: Path) -> dict[str, tuple[float | None, ...]] | None:
    summaries = read_split_summaries(model_dir)
    if summaries is None:
        return None

    return {
        split: tuple(summary["pearson_correlations"][metric]["pearson_r"] for metric in METRICS)
        for split, summary in summaries.items()
    }


if __name__ == "__main__":
    sys.exit(run_analysis(
        SCRIPT_DIR / "results",
        title="Player experience correlations",
        metric_labels=("Linearity", "Leniency", "Player Y mean", "Player Y std."),
        ylabel="Pearson r",
        limits=(-1, 1),
        value_format=".3f",
        load_metrics=load_metrics,
    ))
