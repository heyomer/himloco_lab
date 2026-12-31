# Copyright (c) 2022-2025, The Isaac Lab Project Developers.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""
Configuration classes for custom HIMLOCO terrains.
"""

from dataclasses import MISSING

from isaaclab.terrains import SubTerrainBaseCfg
from isaaclab.terrains.height_field.hf_terrains_cfg import HfTerrainBaseCfg
from isaaclab.utils import configclass
from . import gap_terrains, him_terrains

@configclass
class HfPyramidSlopeWithNoiseCfg(HfTerrainBaseCfg):
    """Configuration for pyramid sloped terrain with random noise overlay.
    """

    function = him_terrains.hf_pyramid_slope_with_noise_terrain
    """Name of the function to generate the terrain."""

    slope_range: tuple[float, float] = MISSING
    """The slope of the terrain (in radians)."""
    
    platform_width: float = 1.0
    """The width of the square platform at the center of the terrain. Defaults to 1.0."""
    
    inverted: bool = False
    """Whether the pyramid is inverted. Defaults to False.

    If True, the terrain is inverted such that the platform is at the bottom and the slopes are upwards.
    """
    
    noise_amplitude_range: tuple[float, float] = MISSING
    """Range of noise amplitude as (min, max). 
    """
    
    noise_step: float = MISSING
    """Step size for noise height sampling in meters.
    """
    
    downsampled_scale: float = MISSING
    """Scale for downsampled noise generation in meters.
    Noise is generated at lower resolution then interpolated up.
    """


@configclass
class HfDiscreteObstaclesTerrainCfg(HfTerrainBaseCfg):
    """Configuration for discrete obstacles terrain.
    
    Generates random rectangular obstacles with varying heights scattered
    across the terrain. Matches HIMLOCO_GO2 implementation.
    """
    
    function = him_terrains.hf_discrete_obstacles_terrain
    """Name of the function to generate the terrain."""
    
    max_height_range: tuple[float, float] = MISSING
    """Range of maximum obstacle height as (min, max) in meters.
    Actual max_height = min + difficulty * (max - min).
    Obstacles will have heights in range: [-max, -max/2, max/2, max].
    """
    
    obstacle_size_range: tuple[float, float] = MISSING
    """Range of obstacle size as (min_size, max_size) in meters.
    Each obstacle is a rectangle with width and length sampled from this range.
    """
    
    num_obstacles: int = MISSING
    """Number of randomly generated rectangular obstacles."""
    
    platform_width: float = 1.0
    """The width of the square flat platform at the center of the terrain in meters.
    This is the spawn area for the robot. Defaults to 1.0.
    """


@configclass
class MeshRandomStairsTerrainCfg(SubTerrainBaseCfg):
    """Isaac Lab pyramid stairs whose step width is drawn for each tile, so every staircase is different."""

    function = him_terrains.random_stairs_terrain

    step_width_range: tuple[float, float] = MISSING
    """Range of the step width [m]. All steps of one staircase have the same width."""

    step_height_range: tuple[float, float] = MISSING
    """Step height at difficulty 0 and the highest step at difficulty 1 [m]."""

    max_incline: float = MISSING
    """Steepest staircase, as step height over step width. Narrow steps are lowered to stay below it."""

    platform_width: float = 2.5
    """Width of the flat platform at the center, where the robot spawns [m]."""

    inverted: bool = False
    """Whether the robot starts at the bottom and climbs outwards, instead of starting at the top."""


@configclass
class HfMixedRingsTerrainCfg(HfTerrainBaseCfg):
    """Square rings of different ground around the spawn platform: stairs, ramps, rough ground and single steps.

    The rings cross any walking direction, so the robot meets the transitions between them wherever it goes.
    """

    function = him_terrains.hf_mixed_rings_terrain

    step_width_range: tuple[float, float] = MISSING
    """Range of the stair step width [m], rounded to the horizontal scale."""

    step_height_range: tuple[float, float] = MISSING
    """Height of stairs and single steps at difficulty 0 and 1 [m]."""

    max_incline: float = MISSING
    """Steepest stairs, as step height over step width."""

    max_slope: float = MISSING
    """Slope of the ramps at difficulty 1."""

    noise_range: tuple[float, float] = MISSING
    """Amplitude of the rough ground at difficulty 0 and 1 [m]."""

    platform_width: float = 2.0
    """Width of the flat platform at the center [m]."""


@configclass
class MeshRingGapsTerrainCfg(SubTerrainBaseCfg):
    """Rings of ground around the start, separated by gaps. The first value of a range is the easiest level."""

    function = gap_terrains.ring_gaps_terrain

    ring_width_range: tuple[float, float] = MISSING
    gap_width_range: tuple[float, float] = MISSING
    max_height_difference: float = 0.05
    hole_depth: float = 0.6
    platform_width: float = 2.0
    border_width: float = 0.5


@configclass
class MeshSteppingStonesTerrainCfg(SubTerrainBaseCfg):
    """Square stones above a deep floor. The first value of a range is the easiest level."""

    function = gap_terrains.stepping_stones_terrain

    stone_width_range: tuple[float, float] = MISSING
    gap_width_range: tuple[float, float] = MISSING
    shift: float = 0.5
    """Largest shift of a stone, as a share of half the gap."""
    max_height_difference: float = 0.05
    hole_depth: float = 0.6
    platform_width: float = 2.0
    border_width: float = 0.5
