"""Terrain with holes: stepping stones, and rings of ground around the start, separated by gaps.

The rings can be crossed in any direction, which fits commands with a random heading. Wide rings are gaps for one long
step, narrow ones are the stepping beams of START (arXiv 2512.13153).
"""

from __future__ import annotations

import numpy as np
import trimesh
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from . import him_terrains_cfg


def _lerp(limits: tuple[float, float], difficulty: float) -> float:
    return limits[0] + difficulty * (limits[1] - limits[0])


def _box(x0, x1, y0, y1, top, bottom) -> trimesh.Trimesh:
    size = (x1 - x0, y1 - y0, top - bottom)
    center = ((x0 + x1) / 2, (y0 + y1) / 2, (top + bottom) / 2)
    return trimesh.creation.box(size, trimesh.transformations.translation_matrix(center))


def _ring(outer: float, inner: float, center: tuple[float, float], top: float, bottom: float) -> list[trimesh.Trimesh]:
    """Square ring between two half widths."""
    x, y = center
    return [
        _box(x - outer, x + outer, y + inner, y + outer, top, bottom),
        _box(x - outer, x + outer, y - outer, y - inner, top, bottom),
        _box(x + inner, x + outer, y - inner, y + inner, top, bottom),
        _box(x - outer, x - inner, y - inner, y + inner, top, bottom),
    ]


def ring_gaps_terrain(difficulty: float, cfg: him_terrains_cfg.MeshRingGapsTerrainCfg):
    """A platform in the middle, then gap, ring, gap, ring and so on up to the border of the tile."""
    half, center = cfg.size[0] / 2, (cfg.size[0] / 2, cfg.size[1] / 2)
    width, gap = _lerp(cfg.ring_width_range, difficulty), _lerp(cfg.gap_width_range, difficulty)
    bottom = -cfg.hole_depth
    at = cfg.platform_width / 2
    meshes = [_box(0.0, cfg.size[0], 0.0, cfg.size[1], bottom, bottom - 0.1)]
    meshes.append(_box(center[0] - at, center[0] + at, center[1] - at, center[1] + at, 0.0, bottom))
    while at + 2.0 * gap + width < half - cfg.border_width:
        # Gaps of slightly different size, so that no fixed step length fits.
        inner = at + gap * np.random.uniform(0.7, 1.0)
        at = inner + width * np.random.uniform(1.0, 1.25)
        top = np.random.uniform(-1.0, 1.0) * _lerp((0.0, cfg.max_height_difference), difficulty)
        meshes += _ring(at, inner, center, top, bottom)
    meshes += _ring(half, at + gap, center, 0.0, bottom)
    return meshes, np.array([*center, 0.0])


def stepping_stones_terrain(difficulty: float, cfg: him_terrains_cfg.MeshSteppingStonesTerrainCfg):
    """Square stones on a grid, each shifted at random within its gap."""
    half, center = cfg.size[0] / 2, (cfg.size[0] / 2, cfg.size[1] / 2)
    width, gap = _lerp(cfg.stone_width_range, difficulty), _lerp(cfg.gap_width_range, difficulty)
    bottom, border = -cfg.hole_depth, cfg.border_width
    platform = cfg.platform_width / 2
    meshes = [_box(0.0, cfg.size[0], 0.0, cfg.size[1], bottom, bottom - 0.1)]
    meshes.append(_box(center[0] - platform, center[0] + platform, center[1] - platform, center[1] + platform, 0.0, bottom))
    meshes += _ring(half, half - border, center, 0.0, bottom)
    inside = cfg.size[0] - 2.0 * border
    count = max(1, round(inside / (width + gap)))
    # The grid fills the tile, so that no wider gap is left at the border.
    pitch = inside / count
    gap, start = pitch - width, border + pitch / 2
    shift, uneven = 0.5 * cfg.shift * gap, _lerp((0.0, cfg.max_height_difference), difficulty)
    for i in range(count):
        for j in range(count):
            x = start + i * pitch + np.random.uniform(-shift, shift)
            y = start + j * pitch + np.random.uniform(-shift, shift)
            # Without the stones that are only partly covered by the platform, the first gap would be much wider.
            if max(abs(x - center[0]), abs(y - center[1])) + width / 2 <= platform:
                continue
            top = np.random.uniform(-uneven, uneven)
            meshes.append(_box(x - width / 2, x + width / 2, y - width / 2, y + width / 2, top, bottom))
    return meshes, np.array([*center, 0.0])
