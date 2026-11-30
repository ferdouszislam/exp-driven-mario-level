#!/usr/bin/env python3
"""Compare player experience metrics between A and A-prime in one ranked split."""

import argparse
import json
from pathlib import Path
from statistics import StatisticsError, correlation
import sys
from tempfile import TemporaryDirectory

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR.parent))

from level_inputs import results_path
from ranked_pair_metrics import METRICS, publish_results, read_ranked_scores, write_pair_csv


CSV_NAME = "pair_metrics.csv"
SUMMARY_NAME = "summary.json"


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
        write_pair_csv(staging / CSV_NAME, rows)
        (staging / SUMMARY_NAME).write_text(
            json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8"
        )
        publish_results(staging, output_dir, (CSV_NAME, SUMMARY_NAME))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("split_dir", type=Path, help="One split folder from the three-level-collections output")
    parser.add_argument("--output-name",
                        help="Folder path relative to results/ (defaults to input folder name and path hash)")
    args = parser.parse_args()

    try:
        split_dir = args.split_dir.resolve()
        output_dir = results_path(SCRIPT_DIR, split_dir, args.output_name)
        rows, metadata = read_ranked_scores(split_dir)
        correlations = {metric: pearson_summary(rows, metric) for metric in METRICS}
        write_results(output_dir, rows, {**metadata, "pearson_correlations": correlations})
    except (OSError, ValueError) as error:
        parser.exit(1, f"Player experience evaluation failed: {error}\n")

    print(f"Scored {len(rows)} A/A-prime pairs in {split_dir.name} "
          f"({metadata['failed_sample_count']} generation failures).")
    for metric, result in correlations.items():
        value = result["pearson_r"]
        display = f"{value:.6f}" if value is not None else f"undefined ({result['status']})"
        print(f"{metric}: Pearson r = {display} ({result['pair_count']} pairs)")
    print(f"Results saved in {output_dir}")


if __name__ == "__main__":
    main()
