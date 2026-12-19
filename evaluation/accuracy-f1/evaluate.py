"""Measure pairwise fun preference accuracy and binary F1 for one checkpoint."""

import argparse
import json
from pathlib import Path
from pickle import UnpicklingError
import sys
from tempfile import TemporaryDirectory

import torch

HERE = Path(__file__).resolve().parent
TRAINING = HERE.parents[1] / "model-training"
sys.path[:0] = [str(TRAINING), str(TRAINING / "concat-latent-space"), str(HERE.parent)]

from data import comparison_tensors, load_test_data
from generate_levels import checkpoint_inputs, resolve_device, restore_model
from level_inputs import results_path
from ranking_metrics import classification_metrics


@torch.inference_mode()
def score_split(model, entries: list[dict], tensors: dict[str, torch.Tensor], *,
                batch_size: int, device: torch.device, seed: int) -> dict:
    """Score both input orders using the same sampled latents for each comparison."""
    torch.manual_seed(seed)
    targets, predictions = [], []
    for offset in range(0, len(entries), batch_size):
        pairs = [comparison_tensors(entry, tensors) for entry in entries[offset:offset + batch_size]]
        preferred, other = zip(*pairs)
        mu_a, log_var_a = model.encode(torch.stack(preferred).to(device))
        mu_b, log_var_b = model.encode(torch.stack(other).to(device))
        z_a = model.reparameterize(mu_a, log_var_a)
        z_b = model.reparameterize(mu_b, log_var_b)
        logits = torch.cat((model.preference_logits(z_a, z_b), model.preference_logits(z_b, z_a)))
        if not logits.isfinite().all().item():
            raise ValueError(f"Non-finite ranking logits in the batch starting at {entries[offset]['instance_id']}")
        predictions.extend((logits.sigmoid() >= 0.5).int().tolist())
        targets.extend([1] * len(pairs) + [0] * len(pairs))
    return {"comparisons": len(entries), **classification_metrics(targets, predictions)}


def evaluate_checkpoint(path: Path, dataset_override: Path | None, device: torch.device) -> dict:
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    model = restore_model(checkpoint, device)
    data, fitting, validation, dataset = checkpoint_inputs(checkpoint, dataset_override)
    test, test_tensors = load_test_data(dataset)
    config = checkpoint["config"]
    batch_size = config.get("batch_size", 16)
    seed = config.get("reporting_seed", (config["seed"] + 1) % (2**32))
    if batch_size < 1:
        raise ValueError("Checkpoint batch size must be positive")

    splits = {}
    for split, entries, tensors in (
        ("train", fitting, data.tensors),
        ("validation", validation, data.tensors),
        ("test", test, test_tensors),
    ):
        splits[split] = score_split(
            model, entries, tensors, batch_size=batch_size, device=device, seed=seed,
        ) if entries else None
    return {
        "checkpoint": str(path),
        "epoch": checkpoint["epoch"],
        "architecture": config["architecture"]["architecture_version"],
        "training_phase": checkpoint.get("training_phase"),
        "dataset": str(dataset),
        "device": str(device),
        "batch_size": batch_size,
        "reporting_seed": seed,
        "splits": splits,
    }


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path, help="Path to one saved .pt model checkpoint")
    parser.add_argument("--dataset", type=Path, help="Override the path to the preprocessed dataset")
    parser.add_argument("--output-name",
                        help="Folder path relative to results/ (defaults to checkpoint stem and path hash)")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda", "mps"), default="auto")
    args = parser.parse_args(argv)
    checkpoint = args.checkpoint.resolve()
    if not checkpoint.is_file():
        parser.error(f"Checkpoint file does not exist: {checkpoint}")

    try:
        output = results_path(HERE, checkpoint, args.output_name)
        device = resolve_device(args.device)
        torch.set_num_threads(4)
        torch.backends.cudnn.deterministic = True
        summary = evaluate_checkpoint(checkpoint, args.dataset, device)
        output.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(prefix=".accuracy-f1-", dir=output) as temp:
            staged = Path(temp) / "summary.json"
            staged.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
            staged.replace(output / "summary.json")
    except (OSError, ValueError, KeyError, TypeError, RuntimeError, UnpicklingError, EOFError) as error:
        parser.exit(1, f"Could not evaluate {checkpoint}: {error}\n")

    for split, metrics in summary["splits"].items():
        if metrics is None:
            print(f"{split}: no recorded comparisons")
        else:
            print(f"{split}: accuracy={metrics['accuracy']:.6f}  F1={metrics['f1_score']:.6f} "
                  f"({metrics['comparisons']} comparisons, {metrics['ordered_examples']} ordered examples)")
    print(f"Results saved in {output / 'summary.json'}")


if __name__ == "__main__":
    main()
