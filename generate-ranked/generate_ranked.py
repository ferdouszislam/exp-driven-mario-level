"""Generate a ranked level for each preferred-first source comparison."""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
import fcntl
from hashlib import sha256
import json
import math
import os
from pathlib import Path, PureWindowsPath
from shutil import copyfile
import sys
import tempfile

import numpy as np
from PIL import Image, ImageDraw, ImageFont
import torch

HERE = Path(__file__).resolve().parent
PROJECT_ROOT = HERE.parent
TRAINING = PROJECT_ROOT / "model-training"
sys.path[:0] = [str(TRAINING), str(TRAINING / "concat-latent-space"), str(HERE)]

from data import INPUT_SHAPE
from generate_levels import DEFAULT_DATASET, discover_checkpoints, resolve_device, restore_model, uses_categorical_tiles
from reconstruction_previews import _binary_encodings, _decoding_policy, _renderer

from latent_search import PriorSearchLimitError, optimize_latent, select_prior_latent
from source_pairs import SourcePair, load_pair, resolve_sources, source_pairs


COLLECTIONS = "three-level-collections"
GENERATED = "generated-levels"


@dataclass(frozen=True)
class SearchSettings:
    n_latent: int
    threshold: float
    learning_rate: float
    radius: float
    steps: int
    max_batches: int


def path_reference(path: Path) -> str:
    if path.is_relative_to(PROJECT_ROOT):
        path = path.relative_to(PROJECT_ROOT)
    return path.as_posix()


def write_json(path: Path, record: dict) -> None:
    path.write_text(json.dumps(record, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def publish_split(staging: Path, output_root: Path, destinations: dict[str, Path],
                  records: dict[str, dict]) -> None:
    """Publish both views of a complete split, restoring both on failure."""
    backup = staging / "previous"
    backup.mkdir()
    directory_fd = os.open(output_root, os.O_RDONLY)
    try:
        fcntl.flock(directory_fd, fcntl.LOCK_EX)
        for view, destination in destinations.items():
            path = destination
            while path != output_root:
                if path.is_symlink():
                    raise ValueError(f"Cannot publish to a symbolic link: {path}")
                path = path.parent
            if destination.exists():
                manifest = destination / "samples.json"
                if not manifest.is_file():
                    raise ValueError(f"Cannot replace an unrecognized output directory: {destination}")
                previous = json.loads(manifest.read_text(encoding="utf-8"))
                if any(previous.get(key) != records[view][key]
                       for key in ("generation", "checkpoint", "source", "split")):
                    raise ValueError(f"Results belong to another checkpoint or source: {destination}")
            destination.parent.mkdir(parents=True, exist_ok=True)

        installed = []
        saved = []
        try:
            for view, destination in destinations.items():
                if destination.exists():
                    destination.replace(backup / view)
                    saved.append(view)
                (staging / view).replace(destination)
                installed.append(view)
        except BaseException:
            for view in reversed(installed):
                destinations[view].replace(staging / view)
            for view in reversed(saved):
                (backup / view).replace(destinations[view])
            raise
    finally:
        os.close(directory_fd)


def save_comparison(path: Path, images: list[Image.Image], labels: list[str]) -> None:
    width, height = images[0].size
    label_height = 36
    row_height = height + label_height
    sheet = Image.new("RGB", (width, row_height * len(images)), "white")
    draw = ImageDraw.Draw(sheet)
    font = ImageFont.load_default(size=24)
    for index, (label, image) in enumerate(zip(labels, images)):
        top = index * row_height
        draw.text((8, top + 4), label, fill="black", font=font)
        sheet.paste(image, (0, top + label_height))
    sheet.save(path, format="PNG")


def generate_pair(model, pair: SourcePair, destination: Path, channels_path: Path, device: torch.device,
                  prior_generator: torch.Generator, latent_dim: int, categorical_tiles: bool,
                  settings: SearchSettings) -> dict:
    preferred, other = load_pair(pair)
    with torch.no_grad():
        input_b = torch.from_numpy(other).unsqueeze(0).to(device=device, dtype=torch.float32)
        anchor = model.reparameterize(*model.encode(input_b))
        if not anchor.isfinite().all().item():
            raise ValueError("Encoder produced a non-finite B latent")

    def report_retry(batches: int) -> None:
        if batches == 1 or batches % 100 == 0:
            print(f"  {pair.instance_id}: trying more prior draws after {batches} batches", flush=True)

    initial, initial_logit, batches = select_prior_latent(
        model, anchor, generator=prior_generator, latent_dim=latent_dim,
        n_latent=settings.n_latent, threshold=settings.threshold,
        max_batches=settings.max_batches, on_retry=report_retry,
    )
    final, final_logit, best_step = optimize_latent(
        model, anchor, initial, initial_logit, steps=settings.steps,
        learning_rate=settings.learning_rate, radius=settings.radius,
    )
    with torch.no_grad():
        logits = model.decode(final)
        if logits.shape != (1, *INPUT_SHAPE) or not logits.isfinite().all().item():
            raise ValueError(f"Expected finite decoder logits of shape {(1, *INPUT_SHAPE)}")
        generated = _binary_encodings(logits, categorical_tiles)[0]

    initial_score, final_score = torch.tensor([initial_logit, final_logit], dtype=torch.float64).sigmoid().tolist()
    filenames = {
        "preferred_image": "A.png",
        "less_preferred_image": "B.png",
        "generated_image": "A_prime.png",
        "comparison_image": "comparison.png",
        "preferred_encoding": "A.npy",
        "less_preferred_encoding": "B.npy",
        "generated_encoding": "A_prime_generated.npy",
        "anchor_latent": "B_latent.npy",
        "initial_latent": "A_prime_initial_latent.npy",
        "latent_vector": "A_prime_latent.npy",
    }
    record = {
        "instance_id": pair.instance_id,
        "preferred_level_id": pair.preferred_level_id,
        "less_preferred_level_id": pair.less_preferred_level_id,
        "prior_batches": batches,
        "prior_draws": batches * settings.n_latent,
        "initial_logit": initial_logit,
        "final_logit": final_logit,
        "initial_score": initial_score,
        "final_score": final_score,
        "best_step": best_step,
        "latent_displacement_l2": (final - initial).norm().item(),
        **filenames,
    }
    destination.mkdir()
    render = _renderer()
    encodings = [preferred, other, generated]
    images = [render(encoding, channels_path=channels_path) for encoding in encodings]
    for key, image in zip(("preferred_image", "less_preferred_image", "generated_image"), images):
        image.save(destination / filenames[key], format="PNG")
    for key, encoding in zip(("preferred_encoding", "less_preferred_encoding", "generated_encoding"), encodings):
        np.save(destination / filenames[key], encoding, allow_pickle=False)
    for key, latent in zip(("anchor_latent", "initial_latent", "latent_vector"), (anchor, initial, final)):
        np.save(destination / filenames[key], latent[0].detach().cpu().numpy(), allow_pickle=False)
    save_comparison(destination / filenames["comparison_image"], images, [
        f"A · Human-preferred source level · {pair.preferred_level_id}",
        f"B · Reference source level · {pair.less_preferred_level_id}",
        f"A' · Generated level · Preference score against B {final_score:.4f}",
    ])
    write_json(destination / "sample.json", record)
    return record


def export_generated_sample(pair_directory: Path, output: Path, sample: dict, number: int) -> dict:
    filenames = {
        "generated_image": f"{number:02d}_generated.png",
        "generated_encoding": f"{number:02d}_generated.npy",
        "latent_vector": f"{number:02d}_latent.npy",
    }
    for key, filename in filenames.items():
        copyfile(pair_directory / sample[key], output / filename)
    return {"sample_number": number, "instance_id": sample["instance_id"], **filenames}


def generate_split(model, checkpoint: dict, checkpoint_path: Path, source: Path, output_root: Path,
                   destinations: dict[str, Path], device: torch.device, seed: int,
                   settings: SearchSettings) -> tuple[int, int]:
    for destination in destinations.values():
        if source.is_relative_to(destination) or destination.is_relative_to(source):
            raise ValueError(f"Output and source directories must be separate: {destination} and {source}")
    channels = checkpoint["channels"]
    pairs = source_pairs(source, channels)
    architecture = checkpoint["config"]["architecture"]
    latent_dim = architecture["latent_dim"]
    categorical_tiles = uses_categorical_tiles(architecture)
    split_offset = int.from_bytes(sha256(source.name.encode("utf-8")).digest()[:4], "big")
    posterior_seed = (seed + split_offset + 2) % (2**32)
    prior_seed = (seed + split_offset + 3) % (2**32)
    torch.manual_seed(posterior_seed)
    if device.type == "mps":
        torch.mps.manual_seed(posterior_seed)
    prior_generator = torch.Generator(device="cpu").manual_seed(prior_seed)
    record = {
        "schema_version": 1,
        "generation": "ranked",
        "checkpoint": path_reference(checkpoint_path),
        "epoch": checkpoint["epoch"],
        "architecture": architecture["architecture_version"],
        "source": path_reference(source),
        "split": source.name,
        "device": str(device),
        "seed": seed,
        "posterior_seed": posterior_seed,
        "prior_seed": prior_seed,
        "latent_dim": latent_dim,
        "search": asdict(settings),
        "decoding": _decoding_policy(categorical_tiles),
        "requested_sample_count": len(pairs),
        "channels_metadata": "channels.json",
        "samples": [],
    }
    generated_record = {
        **record,
        "split": "generated",
        "source_split": source.name,
        "latent_policy": "highest-scoring accepted prior draw followed by projected Adam",
        "comparison_image": None,
        "samples": [],
    }
    failures = []
    with tempfile.TemporaryDirectory(prefix=".generate-", dir=output_root) as temporary:
        staging = Path(temporary)
        collections = staging / COLLECTIONS
        generated = staging / GENERATED
        collections.mkdir()
        generated.mkdir()
        channels_path = collections / record["channels_metadata"]
        write_json(channels_path, channels)
        copyfile(channels_path, generated / channels_path.name)
        for number, pair in enumerate(pairs, 1):
            pair_directory = collections / pair.instance_id
            pair_record = {
                "instance_id": pair.instance_id,
                "sample_metadata": f"{pair.instance_id}/sample.json",
            }
            try:
                sample = generate_pair(model, pair, pair_directory, channels_path, device,
                                       prior_generator, latent_dim, categorical_tiles, settings)
                generated_record["samples"].append(export_generated_sample(pair_directory, generated, sample, number))
            except PriorSearchLimitError as error:
                pair_directory.mkdir()
                write_json(pair_directory / "sample.json", {
                    "instance_id": pair.instance_id,
                    "preferred_level_id": pair.preferred_level_id,
                    "less_preferred_level_id": pair.less_preferred_level_id,
                    "sample_number": number,
                    "status": "failed",
                    "reason": "prior_search_cap",
                    "threshold": error.threshold,
                    "prior_batches": error.prior_batches,
                    "prior_draws": error.prior_draws,
                    "best_score": error.best_score,
                    "error": str(error),
                })
                failures.append(pair_record)
                print(f"  [{number}/{len(pairs)}] Skipped {pair.instance_id} ({error}).",
                      file=sys.stderr, flush=True)
                continue
            except Exception as error:
                raise RuntimeError(f"{pair.instance_id}: {error}") from error
            print(f"  [{number}/{len(pairs)}] {pair.instance_id}: "
                  f"{sample['initial_score']:.4f} to {sample['final_score']:.4f} "
                  f"in {sample['prior_batches']} prior batch(es)", flush=True)
            record["samples"].append({
                **pair_record,
                "generated_encoding": f"{pair.instance_id}/{sample['generated_encoding']}",
                "comparison_image": f"{pair.instance_id}/{sample['comparison_image']}",
            })
        count = len(record["samples"])
        for manifest in (record, generated_record):
            manifest["sample_count"] = count
            manifest["failed_sample_count"] = len(failures)
        record["failures"] = failures
        write_json(collections / "samples.json", record)
        write_json(generated / "samples.json", generated_record)
        publish_split(staging, output_root, destinations, {COLLECTIONS: record, GENERATED: generated_record})
    return count, len(failures)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    search = parser.add_mutually_exclusive_group(required=True)
    search.add_argument("--checkpoint", action="append", type=Path, help="Saved .pt file; repeat for multiple checkpoints")
    search.add_argument("--checkpoints-dir", type=Path, help="Process the .pt files in this folder")
    search.add_argument("--runs-dir", type=Path, help="Find saved checkpoint folders recursively")
    parser.add_argument("--source-level-path", "--source", "--dataset", action="append", type=Path,
                        help="Source split or dataset root; repeat for multiple sources (default: all project splits)")
    parser.add_argument("--output-dir", type=Path, default=HERE / "results", help="Output root (default: generate-ranked/results)")
    parser.add_argument("--output-name", help="Folder path for a single checkpoint relative to each results view")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda", "mps"), default="auto")
    parser.add_argument("--cpu-threads", type=int, default=4)
    parser.add_argument("--seed", type=int, help="Base seed for latent draws (default: saved training seed)")
    parser.add_argument("--n-latent", "--n_latent", type=int, default=100, help="Prior samples per batch (default: 100)")
    parser.add_argument("--threshold", "--rank-threshold", type=float, default=0.5,
                        help="Require a preference score strictly above this value (default: %(default)s)")
    parser.add_argument("--learning-rate", "--lr", type=float, default=3e-4, help="Fixed Adam learning rate (default: 3e-4)")
    parser.add_argument("--radius", "--r", type=float, default=0.5,
                        help="L2 radius around the chosen prior draw (default: %(default)s)")
    parser.add_argument("--steps", type=int, default=100, help="Adam updates per comparison (default: 100)")
    parser.add_argument("--max-batches", type=int, default=1000,
                        help="Prior search limit per comparison (default: %(default)s)")
    args = parser.parse_args(argv)
    if args.n_latent < 1 or args.cpu_threads < 1 or args.max_batches < 1:
        parser.error("--n-latent, --cpu-threads, and --max-batches must be positive")
    if args.steps < 0 or not math.isfinite(args.radius) or args.radius < 0:
        parser.error("--steps and --radius must be finite and nonnegative")
    if not 0 <= args.threshold < 1:
        parser.error("--threshold must be in [0, 1)")
    if not math.isfinite(args.learning_rate) or args.learning_rate <= 0:
        parser.error("--learning-rate must be finite and positive")
    if args.seed is not None and not 0 <= args.seed < 2**32:
        parser.error("--seed must be in [0, 2**32 - 1]")
    if args.output_name is not None:
        relative_path = Path(args.output_name)
        if (
            not relative_path.parts
            or relative_path.anchor
            or PureWindowsPath(args.output_name).is_absolute()
            or ".." in relative_path.parts
            or "\\" in args.output_name
            or "\0" in args.output_name
        ):
            parser.error("--output-name must be a relative folder path within each results view without '..' components")

    try:
        if args.checkpoint:
            checkpoints = list(dict.fromkeys(path.resolve() for path in args.checkpoint))
            if missing := [str(path) for path in checkpoints if not path.is_file()]:
                raise ValueError(f"Missing checkpoint files: {', '.join(missing)}")
        else:
            checkpoints = discover_checkpoints(args.checkpoints_dir or args.runs_dir,
                                               checkpoints_only=args.checkpoints_dir is not None)
        if not checkpoints:
            raise ValueError("No saved .pt checkpoints found")
        if args.output_name is not None and len(checkpoints) != 1:
            raise ValueError("--output-name requires exactly one checkpoint")
        sources = resolve_sources(args.source_level_path or [DEFAULT_DATASET])
        if len({source.name for source in sources}) != len(sources):
            raise ValueError("Source directories must have distinct folder names for the output layout")
        device = resolve_device(args.device)
    except (OSError, ValueError) as error:
        parser.error(str(error))
    return args, checkpoints, sources, device


def main(argv=None) -> None:
    args, checkpoints, sources, device = parse_args(argv)
    torch.set_num_threads(args.cpu_threads)
    output_root = args.output_dir.resolve()
    settings = SearchSettings(
        n_latent=args.n_latent, threshold=args.threshold, learning_rate=args.learning_rate,
        radius=args.radius, steps=args.steps, max_batches=args.max_batches,
    )
    failed = False
    capped_pairs = 0
    for checkpoint_path in checkpoints:
        print(f"Checkpoint {checkpoint_path} on {device}", flush=True)
        try:
            checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
            model = restore_model(checkpoint, device).requires_grad_(False)
            seed = checkpoint["config"]["seed"] if args.seed is None else args.seed
            checkpoint_id = sha256(path_reference(checkpoint_path).encode("utf-8")).hexdigest()[:12]
            checkpoint_name = args.output_name or f"{checkpoint_path.stem}-{checkpoint_id}"
            output_root.mkdir(parents=True, exist_ok=True)
        except Exception as error:
            print(f"Failed {checkpoint_path}: {error}", file=sys.stderr, flush=True)
            failed = True
            continue
        for source in sources:
            destinations = {view: output_root / view / checkpoint_name / source.name for view in (COLLECTIONS, GENERATED)}
            print(f"Generating levels for {source.name}", flush=True)
            try:
                count, capped_count = generate_split(model, checkpoint, checkpoint_path, source, output_root,
                                                     destinations, device, seed, settings)
            except Exception as error:
                print(f"Failed {source}: {error}", file=sys.stderr, flush=True)
                failed = True
                continue
            capped_pairs += capped_count
            print(f"Generated {count} ranked levels in {destinations[GENERATED]}", flush=True)
            print(f"Three-level collections in {destinations[COLLECTIONS]}", flush=True)
    print(f"{capped_pairs} ranked level(s) failed to generate at the prior-search cap.", flush=True)
    if failed or capped_pairs:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
