"""Read split summaries and plot a train, validation, and test comparison."""

from collections.abc import Callable
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from matplotlib.figure import Figure


SPLIT_NAMES = ("train", "validation", "test")
SPLIT_COLORS = ("#2879a6", "#d08b28", "#36866c")
CHART_NAME = "train-val-test-analysis.png"
SplitMetrics = dict[str, tuple[float | None, ...]]


def read_summary(path: Path) -> dict:
    try:
        summary = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as error:
        raise ValueError(f"Invalid JSON in {path}: {error}") from error
    if not isinstance(summary, dict):
        raise ValueError(f"Expected a JSON object in {path}")
    return summary


def read_split_summaries(directory: Path) -> dict[str, dict] | None:
    summaries = {split: directory / f"{split}_set" / "summary.json" for split in SPLIT_NAMES}
    if not all(path.is_file() for path in summaries.values()):
        return None
    return {split: read_summary(path) for split, path in summaries.items()}


def find_model_dirs(results_dir: Path, *, split_wrapper: str | None = None) -> list[Path]:
    """Find each model directory containing a combined summary or split summaries."""
    split_names = {f"{split}_set" for split in SPLIT_NAMES}
    model_dirs = set()
    for summary_path in results_dir.rglob("summary.json"):
        if not summary_path.is_file():
            continue
        model_dir = summary_path.parent
        if model_dir != results_dir and model_dir.name in split_names:
            model_dir = model_dir.parent
            if model_dir != results_dir and model_dir.name == split_wrapper:
                model_dir = model_dir.parent
        model_dirs.add(model_dir)
    return sorted(model_dirs)


def save_chart(
    model_dir: Path,
    scores: SplitMetrics,
    *,
    title: str,
    metric_labels: tuple[str, ...],
    ylabel: str,
    limits: tuple[float, float],
    value_format: str,
    reference_line: tuple[float, str] | None = None,
) -> Path:
    figure = Figure(figsize=(max(6, 2.3 * len(metric_labels)), 4.5), layout="constrained")
    figure.suptitle(title, fontsize=16, fontweight="bold")
    axis = figure.subplots()
    axis.set_title(model_dir.name, fontsize=10, pad=12)
    axis.set_ylabel(ylabel)
    axis.set_axisbelow(True)
    axis.grid(axis="y", color="#dbe1e5", linewidth=0.7)
    axis.spines[["top", "right"]].set_visible(False)
    axis.axhline(0, color="#6e7880", linewidth=0.8)

    positions = range(len(metric_labels))
    width = 0.24
    lower, upper = limits
    for offset, split, color in zip((-1, 0, 1), SPLIT_NAMES, SPLIT_COLORS, strict=True):
        values = scores[split]
        for label, value in zip(metric_labels, values, strict=True):
            # A perfect Pearson correlation can exceed its bound by a rounding error.
            if value is not None and not lower - 1e-12 <= value <= upper + 1e-12:
                raise ValueError(f"{split} {label} is outside the score range: {value}")

        centers = [position + offset * width for position in positions]
        heights = [value if value is not None else 0 for value in values]
        axis.bar(centers, heights, width=width * 0.88, label=split.title(), color=color)
        for x, height, value in zip(centers, heights, values, strict=True):
            axis.annotate(
                "N/A" if value is None else format(value, value_format),
                (x, height),
                xytext=(0, -5 if height < 0 else 5),
                textcoords="offset points",
                ha="center",
                va="top" if height < 0 else "bottom",
                fontsize=8.5,
            )

    if reference_line is not None:
        value, label = reference_line
        axis.axhline(value, color="#513c79", linestyle="--", linewidth=1.25, label=label, zorder=2.5)

    padding = (upper - lower) * 0.08
    axis.set_ylim(lower - padding if lower < 0 else lower, upper + padding)
    axis.set_xticks(positions, metric_labels)
    axis.set_xlim(-0.5, len(metric_labels) - 0.5)
    legend_columns = 4 if reference_line is not None else 3
    axis.legend(loc="upper center", bbox_to_anchor=(0.5, -0.14), ncols=legend_columns, frameon=False)

    output = model_dir / CHART_NAME
    with TemporaryDirectory(dir=model_dir, prefix=".split-chart-") as temporary_dir:
        temporary_chart = Path(temporary_dir) / CHART_NAME
        figure.savefig(temporary_chart, dpi=180)
        temporary_chart.replace(output)
    return output


def run_analysis(
    results_dir: Path,
    *,
    title: str,
    metric_labels: tuple[str, ...],
    ylabel: str,
    limits: tuple[float, float],
    value_format: str,
    load_metrics: Callable[[Path], SplitMetrics | None],
    reference_line: tuple[float, str] | None = None,
    recursive: bool = False,
    split_wrapper: str | None = None,
) -> int:
    failed = False
    model_dirs = (find_model_dirs(results_dir, split_wrapper=split_wrapper) if recursive
                  else sorted(results_dir.iterdir()))
    for model_dir in model_dirs:
        if not model_dir.is_dir():
            continue
        model_name = model_dir.relative_to(results_dir)
        try:
            scores = load_metrics(model_dir)
            if scores is None:
                print(f"Skipped {model_name} (requires train, validation, and test summaries)")
                continue
            output = save_chart(
                model_dir,
                scores,
                title=title,
                metric_labels=metric_labels,
                ylabel=ylabel,
                limits=limits,
                value_format=value_format,
                reference_line=reference_line,
            )
        except (OSError, KeyError, TypeError, ValueError) as error:
            failed = True
            print(f"Error processing {model_name}: {error}")
        else:
            print(f"Saved {output}")
    return int(failed)
