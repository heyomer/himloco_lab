# Copyright (c) 2022-2025, The Isaac Lab Project Developers.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""
Custom terrain generation functions for HIMLOCO.
"""

from __future__ import annotations

import numpy as np
import scipy.interpolate as interpolate
from typing import TYPE_CHECKING

from isaaclab.terrains.height_field.utils import height_field_to_mesh
from isaaclab.terrains.trimesh import mesh_terrains
from isaaclab.terrains.trimesh.mesh_terrains_cfg import MeshPyramidStairsTerrainCfg

if TYPE_CHECKING:
    from . import him_terrains_cfg


@height_field_to_mesh
def hf_pyramid_slope_with_noise_terrain(
    difficulty: float, 
    cfg: him_terrains_cfg.HfPyramidSlopeWithNoiseCfg
) -> np.ndarray:
    """
    Generate pyramid sloped terrain with random uniform noise overlay.
    
    Args:
        difficulty: The difficulty of the terrain (0 to 1).
        cfg: The configuration for the terrain.
    """
    # Import the pyramid slope terrain function
    from isaaclab.terrains.height_field import hf_terrains
    
    # Use the unwrapped function to get raw height field without mesh conversion
    pyramid_func = hf_terrains.pyramid_sloped_terrain.__wrapped__
    height_field = pyramid_func(difficulty, cfg)  # Returns int16 array in discrete units
    
    # Calculate noise parameters based on difficulty
    amplitude = cfg.noise_amplitude_range[0] + difficulty * (
        cfg.noise_amplitude_range[1] - cfg.noise_amplitude_range[0]
    )
    
    # Generate downsampled random noise
    downsampled_scale = cfg.downsampled_scale
    noise_step = cfg.noise_step
    
    # Calculate downsampled dimensions
    width = height_field.shape[0]
    length = height_field.shape[1]
    horizontal_scale = cfg.horizontal_scale
    vertical_scale = cfg.vertical_scale
    
    width_downsampled = int(width * horizontal_scale / downsampled_scale)
    length_downsampled = int(length * horizontal_scale / downsampled_scale)
    
    # CRITICAL: Convert noise heights to discrete units (divide by vertical_scale)
    # This matches how isaacgym terrain_utils works
    height_min = int(-amplitude / vertical_scale)
    height_max = int(amplitude / vertical_scale)
    height_step = int(noise_step / vertical_scale)
    
    # Generate random heights in discrete units
    heights_range = np.arange(height_min, height_max + height_step, height_step)
    height_field_downsampled = np.random.choice(heights_range, (width_downsampled, length_downsampled))
    
    # Interpolate to full resolution using spline interpolation
    x = np.linspace(0, width * horizontal_scale, width_downsampled)
    y = np.linspace(0, length * horizontal_scale, length_downsampled)
    f = interpolate.RectBivariateSpline(x, y, height_field_downsampled)
    
    x_upsampled = np.linspace(0, width * horizontal_scale, width)
    y_upsampled = np.linspace(0, length * horizontal_scale, length)
    noise_field = f(x_upsampled, y_upsampled)
    
    # Round to nearest integer to maintain int16 discrete representation
    height_field = height_field + np.rint(noise_field).astype(np.int16)
    
    return height_field


@height_field_to_mesh
def hf_discrete_obstacles_terrain(
    difficulty: float,
    cfg: him_terrains_cfg.HfDiscreteObstaclesTerrainCfg
) -> np.ndarray:
    """
    Generate a terrain with discrete rectangular obstacles.
    
    This matches HIMLOCO_GO2 implementation with random rectangular obstacles
    of varying heights scattered across the terrain.
    
    From HIMLOCO_GO2 legged_gym (using isaacgym terrain_utils):
    ```python
    discrete_obstacles_terrain(terrain, discrete_obstacles_height, 
                              rectangle_min_size, rectangle_max_size, 
                              num_rectangles, platform_size=3.)
    ```
    
    Args:
        difficulty: The difficulty of the terrain (0 to 1).
        cfg: The configuration for the terrain.
    
    Returns:
        The height field as a 2D numpy array with discretized heights (int16).
    """
    # Calculate obstacle height based on difficulty
    max_height = cfg.max_height_range[0] + difficulty * (
        cfg.max_height_range[1] - cfg.max_height_range[0]
    )
    
    # Switch parameters to discrete units
    max_height_discrete = int(max_height / cfg.vertical_scale)
    min_size = int(cfg.obstacle_size_range[0] / cfg.horizontal_scale)
    max_size = int(cfg.obstacle_size_range[1] / cfg.horizontal_scale)
    platform_size = int(cfg.platform_width / cfg.horizontal_scale)
    
    # Calculate terrain dimensions
    width_pixels = int(cfg.size[0] / cfg.horizontal_scale)
    length_pixels = int(cfg.size[1] / cfg.horizontal_scale)
    
    # Initialize height field
    height_field = np.zeros((width_pixels, length_pixels), dtype=np.int16)
    
    # Define height range for obstacles (matching HIMLOCO)
    # [-max_height, -max_height // 2, max_height // 2, max_height]
    height_range = [
        -max_height_discrete,
        -max_height_discrete // 2,
        max_height_discrete // 2,
        max_height_discrete
    ]
    
    # Define size ranges with step of 4 (matching HIMLOCO)
    width_range = list(range(min_size, max_size, 4))
    length_range = list(range(min_size, max_size, 4))
    
    # Generate random rectangular obstacles
    for _ in range(cfg.num_obstacles):
        if len(width_range) == 0 or len(length_range) == 0:
            break
            
        width = np.random.choice(width_range)
        length = np.random.choice(length_range)
        
        # Ensure we don't go out of bounds
        if width_pixels - width <= 0 or length_pixels - length <= 0:
            continue
            
        start_i = np.random.choice(range(0, width_pixels - width, 4))
        start_j = np.random.choice(range(0, length_pixels - length, 4))
        
        # Set obstacle height
        height_field[start_i:start_i + width, start_j:start_j + length] = np.random.choice(height_range)
    
    # Create flat platform at center (for robot spawn)
    x1 = (width_pixels - platform_size) // 2
    x2 = (width_pixels + platform_size) // 2
    y1 = (length_pixels - platform_size) // 2
    y2 = (length_pixels + platform_size) // 2
    height_field[x1:x2, y1:y2] = 0
    
    return height_field


def random_stairs_terrain(difficulty: float, cfg: him_terrains_cfg.MeshRandomStairsTerrainCfg):
    """Pyramid stairs of Isaac Lab with a random step width and a limited incline."""
    step_width = np.random.uniform(*cfg.step_width_range)
    low, high = cfg.step_height_range
    high = min(high, cfg.max_incline * step_width)
    step_height = low + difficulty * (high - low)
    stairs = MeshPyramidStairsTerrainCfg(
        size=cfg.size,
        step_height_range=(step_height, step_height),
        step_width=step_width,
        platform_width=cfg.platform_width,
        border_width=0.0,
    )
    function = mesh_terrains.inverted_pyramid_stairs_terrain if cfg.inverted else mesh_terrains.pyramid_stairs_terrain
    return function(difficulty, stairs)


@height_field_to_mesh
def hf_mixed_rings_terrain(difficulty: float, cfg: him_terrains_cfg.HfMixedRingsTerrainCfg) -> np.ndarray:
    """Heights that depend on the square distance to the center, built ring by ring from random pieces.

    The outer edge always ends at height zero, so that the tile fits its neighbours.
    """
    scale = cfg.horizontal_scale
    width, length = int(cfg.size[0] / scale), int(cfg.size[1] / scale)
    x = np.abs(np.arange(width) - (width - 1) / 2.0)
    y = np.abs(np.arange(length) - (length - 1) / 2.0)
    ring = np.floor(np.maximum(x[:, None], y[None, :])).astype(int)
    num_rings = ring.max() + 1

    low, high = cfg.step_height_range
    noise = cfg.noise_range[0] + difficulty * (cfg.noise_range[1] - cfg.noise_range[0])
    profile = [0.0] * int(round(cfg.platform_width / 2.0 / scale))
    rough = np.zeros(num_rings, dtype=bool)
    previous = None
    while len(profile) < num_rings:
        kind = np.random.choice([k for k in ("stairs", "ramp", "rough", "step") if k != previous])
        previous = kind
        sign = np.random.choice([-1.0, 1.0])
        if kind == "stairs":
            tread = max(1, int(round(np.random.uniform(*cfg.step_width_range) / scale)))
            top = min(high, cfg.max_incline * tread * scale)
            rise = sign * (low + difficulty * (max(top, low) - low))
            for _ in range(np.random.randint(2, 5)):
                profile += [profile[-1] + rise] * tread
        elif kind == "ramp":
            slope = sign * difficulty * cfg.max_slope * scale
            for _ in range(np.random.randint(8, 15)):
                profile.append(profile[-1] + slope)
        elif kind == "rough":
            start, size = len(profile), np.random.randint(8, 15)
            rough[start : start + size] = True
            profile += [profile[-1]] * size
        else:
            profile += [profile[-1] + sign * (low + difficulty * (high - low))] * np.random.randint(5, 10)
        # A short landing between two pieces.
        profile += [profile[-1]] * np.random.randint(3, 7)
    profile = np.array(profile[:num_rings])
    heights = (profile - profile[-1])[ring]
    heights += rough[ring] * np.random.uniform(-noise, noise, size=heights.shape)
    return np.rint(heights / cfg.vertical_scale).astype(np.int16)
