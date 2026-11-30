"""Find generated checkpoints and decode their saved terrain arrays."""

from dataclasses import dataclass
from hashlib import sha256
import json
from pathlib import Path, PureWindowsPath
import sys

import numpy as np


REPO_ROOT = Path(__file__).resolve().parents[1]
DATASET_DIR = REPO_ROOT / "datasets" / "fun-study-dataset-analysis"
sys.path.insert(0, str(DATASET_DIR))
from encoding_to_level_image import decode_encoding


@dataclass(frozen=True)
class Sample:
    epoch: str
    path: Path
    channels_path: Path
    relative_path: str


def read_epoch_samples(input_dir: Path) -> list[Sample]:
    """Read the generated samples belonging directly to one epoch directory."""
    root = input_dir.resolve()
    if not root.is_dir():
        raise ValueError(f"Generated levels directory does not exist: {root}")

    has_samples = (root / "samples.json").is_file() or any(root.glob("*_generated.npy"))
    if not has_samples or any(path.is_dir() for path in root.glob("epoch_*")):
        raise ValueError(f"Expected one generated epoch directory, such as generated/epoch_085: {root}")

    channels, paths = _epoch_files(root)
    return [Sample(root.name, path, channels, path.name) for path in paths]


def _epoch_files(folder: Path) -> tuple[Path, list[Path]]:
    manifest_path = folder / "samples.json"
    if manifest_path.is_file():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if not isinstance(manifest, dict) or manifest.get("split") != "generated":
            raise ValueError(f"Expected a generated sample manifest: {manifest_path}")
        entries = manifest.get("samples")
        if not isinstance(entries, list) or any(not isinstance(entry, dict) for entry in entries):
            raise ValueError(f"Invalid samples list in {manifest_path}")
        names = [entry.get("generated_encoding") for entry in entries]
        channels_name = manifest.get("channels_metadata", "channels.json")
        if not isinstance(channels_name, str) or Path(channels_name).name != channels_name:
            raise ValueError(f"Invalid channel codebook filename in {manifest_path}")
        if any(not isinstance(name, str) or Path(name).name != name
               or not name.endswith("_generated.npy") for name in names):
            raise ValueError(f"Invalid generated array filename in {manifest_path}")
        if len(set(names)) != len(names) or manifest.get("sample_count", len(names)) != len(names):
            raise ValueError(f"Duplicate arrays or incorrect sample count in {manifest_path}")
        paths = [folder / name for name in names]
    else:
        channels_name = "channels.json"
        paths = sorted(folder.glob("*_generated.npy"))

    if not paths:
        raise ValueError(f"No generated arrays found in {folder}")
    channels = folder / channels_name
    for path in [channels, *paths]:
        if not path.is_file():
            raise ValueError(f"Missing evaluation input: {path}")
    return channels, paths


def read_tiles(sample: Sample) -> np.ndarray:
    """Decode tiles with the generating checkpoint's codebook."""
    return read_tile_grid(sample.path, sample.channels_path)


def read_tile_grid(path: Path, channels_path: Path) -> np.ndarray:
    """Decode an evaluation input with its own tile codebook."""
    tiles, _ = read_level_grids(path, channels_path)
    return tiles


def read_level_grids(path: Path, channels_path: Path) -> tuple[np.ndarray, np.ndarray]:
    """Decode the tile grid and path mask from an evaluation input."""
    try:
        encoding = np.load(path, allow_pickle=False)
        tiles, path_mask = decode_encoding(encoding, channels_path=channels_path)
    except (OSError, EOFError, ValueError, KeyError, TypeError) as error:
        raise ValueError(f"Cannot decode {path}: {error}") from error
    if tiles.shape != (16, 176):
        raise ValueError(f"Expected a 16×176 tile map in {path}, got {tiles.shape}")
    return tiles, path_mask


def results_path(script_dir: Path, input_path: Path, output_name: str | None = None) -> Path:
    """Choose a folder relative to the evaluator's results directory."""
    if output_name is None:
        path = input_path.resolve()
        reference = path.relative_to(REPO_ROOT) if path.is_relative_to(REPO_ROOT) else path
        input_id = sha256(reference.as_posix().encode("utf-8")).hexdigest()[:12]
        name = path.stem if path.is_file() else path.name
        relative_path = Path(f"{name}-{input_id}")
    else:
        relative_path = Path(output_name)
        if (
            not relative_path.parts
            or relative_path.anchor
            or PureWindowsPath(output_name).is_absolute()
            or ".." in relative_path.parts
            or "\\" in output_name
            or "\0" in output_name
        ):
            raise ValueError("--output-name must be a relative folder path inside results/ without '..' components")

    results_dir = script_dir.resolve() / "results"
    destination = results_dir / relative_path
    folder = destination
    while folder != results_dir:
        if folder.is_symlink():
            raise ValueError(f"Cannot write results to a symbolic link: {folder}")
        folder = folder.parent
    return destination
