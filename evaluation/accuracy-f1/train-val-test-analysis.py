"""Plot ranking accuracy and F1 across the train, validation, and test splits."""

from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

from split_charts import SPLIT_NAMES, read_split_summaries, read_summary, run_analysis


def load_metrics(model_dir: Path) -> dict[str, tuple[float, float]] | None:
    split_summaries = read_split_summaries(model_dir)
    if split_summaries is None:
        # The accuracy evaluator writes one summary for all splits.
        summary_path = model_dir / "summary.json"
        if not summary_path.is_file():
            return None
        splits = read_summary(summary_path)["splits"]
    else:
        splits = {
            split: summary["splits"].get(split) if "splits" in summary else summary
            for split, summary in split_summaries.items()
        }

    if any(splits.get(split) is None for split in SPLIT_NAMES):
        return None
    return {
        split: (splits[split]["accuracy"], splits[split]["f1_score"])
        for split in SPLIT_NAMES
    }


if __name__ == "__main__":
    raise SystemExit(run_analysis(
        HERE / "results",
        title="Ranking accuracy and F1",
        metric_labels=("Accuracy", "F1"),
        ylabel="Score",
        limits=(0, 1),
        value_format=".3f",
        load_metrics=load_metrics,
        recursive=True,
    ))
