"""Compare A* playability percentages across the three dataset splits."""

from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

from split_charts import read_split_summaries, run_analysis


def load_metrics(model_dir: Path) -> dict[str, tuple[float]] | None:
    summaries = read_split_summaries(model_dir)
    if summaries is None:
        summaries = read_split_summaries(model_dir / "generated-ranked")
    if summaries is None:
        return None

    return {
        split: (summary["overall"]["playability_percent"],)
        for split, summary in summaries.items()
    }


if __name__ == "__main__":
    raise SystemExit(run_analysis(
        HERE / "results",
        title="A* playability",
        metric_labels=("Playability",),
        ylabel="Levels cleared (%)",
        limits=(0, 100),
        value_format=".2f",
        load_metrics=load_metrics,
        recursive=True,
        split_wrapper="generated-ranked",
    ))
