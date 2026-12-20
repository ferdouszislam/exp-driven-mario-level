"""Compare mean minimum normalized Hamming distance across dataset splits."""

from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

from split_charts import read_split_summaries, run_analysis


# Two ground rows and 14 empty rows differ from the closest default training grid at 116 tiles.
FLAT_LEVEL_NOVELTY = 116 / (16 * 176)


def load_metrics(model_dir: Path) -> dict[str, tuple[float]] | None:
    summaries = read_split_summaries(model_dir)
    if summaries is None:
        summaries = read_split_summaries(model_dir / "generated-ranked")
    if summaries is None:
        return None

    return {
        split: (summary["overall"]["mean_min_normalized_hamming_distance"],)
        for split, summary in summaries.items()
    }


if __name__ == "__main__":
    raise SystemExit(run_analysis(
        HERE / "results",
        title="Level novelty",
        metric_labels=("Novelty",),
        ylabel="Mean minimum normalized Hamming distance",
        limits=(0, 1),
        value_format=".5f",
        load_metrics=load_metrics,
        reference_line=(FLAT_LEVEL_NOVELTY, f"Flat level ({FLAT_LEVEL_NOVELTY:.6f})"),
        recursive=True,
        split_wrapper="generated-ranked",
    ))
