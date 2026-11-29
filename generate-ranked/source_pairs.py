"""Read preferred-first comparison directories from prepared Mario data."""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path

import numpy as np

from data import INPUT_SHAPE, _check_channels


SPLIT_NAMES = ("train_set", "validation_set", "test_set")


@dataclass(frozen=True)
class SourcePair:
    instance_id: str
    preferred_level_id: str
    less_preferred_level_id: str
    preferred_path: Path
    less_preferred_path: Path


def resolve_sources(paths: list[Path]) -> list[Path]:
    """Expand dataset roots and accept split directories at any location."""
    sources = []
    for path in paths:
        source = path.resolve(strict=True)
        if not source.is_dir():
            raise ValueError(f"Expected a source directory: {path}")
        splits = [source / name for name in SPLIT_NAMES if (source / name).is_dir()]
        sources.extend(split.resolve() for split in (splits or [source]))
    return list(dict.fromkeys(sources))


def source_pairs(source: Path, channels: dict) -> list[SourcePair]:
    """Read each original comparison once, in stable instance order."""
    _check_channels(channels)
    for directory in (source, source.parent):
        channels_file = directory / "channels.json"
        if channels_file.is_file():
            try:
                _check_channels(json.loads(channels_file.read_text(encoding="utf-8")))
            except ValueError as error:
                raise ValueError(f"Invalid source channel codebook {channels_file}: {error}") from error
            break

    pairs = []
    for directory in sorted(source.iterdir()):
        if not directory.is_dir() or directory.name.startswith("."):
            continue
        ranking = directory / "ranking.txt"
        level_ids = ranking.read_text(encoding="utf-8").splitlines()
        if len(level_ids) != 2 or len(set(level_ids)) != 2 or any(
            level_id in ("", ".", "..") or Path(level_id).name != level_id
            for level_id in level_ids
        ):
            raise ValueError(f"Expected two distinct level IDs in preferred-first order: {ranking}")
        preferred, other = level_ids
        preferred_path = directory / f"{preferred}.npy"
        other_path = directory / f"{other}.npy"
        for path in (preferred_path, other_path):
            if not path.is_file():
                raise ValueError(f"Missing level encoding: {path}")
        pairs.append(SourcePair(directory.name, preferred, other, preferred_path, other_path))

    if not pairs:
        raise ValueError(f"No comparison directories in {source}")
    return pairs


def _load_encoding(path: Path) -> np.ndarray:
    encoding = np.load(path, allow_pickle=False)
    if encoding.shape != INPUT_SHAPE or encoding.dtype != np.uint8:
        raise ValueError(f"Expected uint8 {INPUT_SHAPE} array: {path}")
    if not np.all((encoding == 0) | (encoding == 1)) or not np.all(encoding[:21].sum(axis=0) == 1):
        raise ValueError(f"Expected one tile and an independent binary path channel per cell: {path}")
    return encoding


def load_pair(pair: SourcePair) -> tuple[np.ndarray, np.ndarray]:
    """Return the source encodings in A, B order."""
    return _load_encoding(pair.preferred_path), _load_encoding(pair.less_preferred_path)
