"""Mark each first-convolution filter's strongest window on both complete levels."""

from __future__ import annotations

from colorsys import hsv_to_rgb
from collections.abc import Sequence
from dataclasses import dataclass
from functools import lru_cache
import importlib.util
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont


RENDERER_PATH = (Path(__file__).resolve().parents[2]
                 / "datasets/fun-study-dataset-analysis/encoding_to_level_image.py")
INK = "#18273a"
MARGIN = 24


@dataclass(frozen=True)
class FilterMaximum:
    channel: int
    row: int
    column: int
    value: float
    input_rows: tuple[int, ...]
    input_columns: tuple[int, ...]


@dataclass(frozen=True)
class LevelObservation:
    label: str
    level_id: str
    encoding: np.ndarray
    maxima: tuple[FilterMaximum, ...]


@lru_cache(maxsize=1)
def _renderer():
    spec = importlib.util.spec_from_file_location("mario_encoding_renderer", RENDERER_PATH)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load level renderer: {RENDERER_PATH}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _draw_level_image(canvas: Image.Image, left: int, top: int, level: LevelObservation,
                      channels: dict, tile_size: int) -> None:
    renderer = _renderer()
    tiles, path_mask = renderer.decode_encoding(level.encoding, channels=channels)
    canvas.paste(renderer.level_to_image(tiles, path_mask), (left, top))
    draw = ImageDraw.Draw(canvas)
    windows = sorted({(maximum.input_columns, maximum.input_rows) for maximum in level.maxima})
    for index, (columns, rows) in enumerate(windows):
        # Spread successive outlines around the hue wheel to distinguish nearby boxes.
        hue = (0.07 + index * 0.61803398875) % 1
        color = tuple(round(component * 255) for component in hsv_to_rgb(hue, 0.75, 1))
        inset = 3 * (index % 2)  # Separate alternating strokes along shared edges.
        x0 = left + columns[0] * tile_size + inset
        y0 = top + rows[0] * tile_size + inset
        x1 = left + (columns[-1] + 1) * tile_size - 1 - inset
        y1 = top + (rows[-1] + 1) * tile_size - 1 - inset
        draw.rectangle((x0, y0, x1, y1), outline=INK, width=4)
        draw.rectangle((x0 + 1, y0 + 1, x1 - 1, y1 - 1), outline=color, width=2)


def save_pair_png(output: Path, levels: Sequence[LevelObservation],
                  channels: dict, checkpoint_name: str) -> None:
    """Save both labeled levels with colored outlines around their strongest windows."""
    tile_size = _renderer().TILE_PIXELS
    level_height, level_width = levels[0].encoding.shape[-2:]
    maxima = [maximum for level in levels for maximum in level.maxima]
    horizontal_padding = tile_size * max(
        max(-maximum.input_columns[0], maximum.input_columns[-1] - level_width + 1)
        for maximum in maxima
    )
    vertical_padding = tile_size * max(
        max(-maximum.input_rows[0], maximum.input_rows[-1] - level_height + 1)
        for maximum in maxima
    )
    image_left = MARGIN + max(0, horizontal_padding)
    vertical_padding = max(0, vertical_padding)
    panel_top = MARGIN + 56
    panel_height = 44 + 2 * vertical_padding + level_height * tile_size + MARGIN
    width = 2 * image_left + level_width * tile_size
    height = panel_top + len(levels) * panel_height

    model_font = ImageFont.load_default(size=32)
    level_font = ImageFont.load_default(size=28)
    canvas = Image.new("RGB", (width, height), "white")
    draw = ImageDraw.Draw(canvas)
    draw.text((image_left, MARGIN), checkpoint_name, font=model_font, fill=INK)
    for level in levels:
        draw.text((image_left, panel_top), f"Level {level.label}  |  {level.level_id}", font=level_font, fill=INK)
        _draw_level_image(canvas, image_left, panel_top + 44 + vertical_padding, level, channels, tile_size)
        panel_top += panel_height

    canvas.save(output, format="PNG")
