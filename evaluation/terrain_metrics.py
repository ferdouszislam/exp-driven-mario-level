"""Calculate the project’s linearity and leniency metrics from a tile grid."""

from dataclasses import dataclass

import numpy as np


TERRAIN_TILES = tuple("X#%tT")


@dataclass(frozen=True)
class LevelScores:
    width_columns: int
    terrain_columns: int
    linearity: float | None
    leniency: float
    mushroom_blocks: int
    enemy_tiles: int
    flower_pipes: int
    gap_columns: int


def count_flower_pipes(tiles: np.ndarray) -> int:
    """Count flower-pipe heads with the same grouping as the project renderer."""
    pipe = np.isin(tiles, ("t", "T"))
    visited = np.zeros_like(pipe)
    height, width = tiles.shape
    count = 0
    for row, column in np.argwhere(pipe):
        if visited[row, column]:
            continue
        columns = [column]
        right = column + 1
        if right < width and pipe[row, right] and not visited[row, right]:
            columns.append(right)
        if any(tiles[row, head_column] == "T" for head_column in columns):
            count += 1
        for pipe_column in columns:
            current_row = row
            while (current_row < height and pipe[current_row, pipe_column]
                   and not visited[current_row, pipe_column]):
                visited[current_row, pipe_column] = True
                current_row += 1
    return count


def score_level(tiles: np.ndarray) -> LevelScores:
    terrain = np.isin(tiles, TERRAIN_TILES)
    columns = np.flatnonzero(terrain.any(axis=0))
    linearity = None
    if columns.size >= 3:
        heights = tiles.shape[0] - 1 - terrain[:, columns].argmax(axis=0)
        centered_columns = columns - columns.mean()
        centered_heights = heights - heights.mean()
        slope = (centered_columns @ centered_heights) / (centered_columns @ centered_columns)
        residuals = centered_heights - slope * centered_columns
        mean_error = float(np.abs(residuals).mean())
        linearity = -mean_error if mean_error else 0.0

    mushrooms = int(np.count_nonzero(np.isin(tiles, ("@", "U"))))
    enemies = int(np.count_nonzero(np.isin(tiles, tuple("gkrKRy"))))
    flower_pipes = count_flower_pipes(tiles)
    ground = np.isin(tiles[-2:], ("X", "#")).any(axis=0)
    gap_columns = int(np.count_nonzero(~ground))
    leniency = mushrooms - enemies - 0.5 * flower_pipes - 0.5 * gap_columns
    return LevelScores(tiles.shape[1], int(columns.size), linearity, leniency,
                       mushrooms, enemies, flower_pipes, gap_columns)
