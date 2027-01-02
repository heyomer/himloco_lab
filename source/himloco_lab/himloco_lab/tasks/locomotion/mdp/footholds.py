"""Rewards and terminations of p01 for the places where the feet stand."""

from __future__ import annotations

import torch
from typing import TYPE_CHECKING

from isaaclab.envs.mdp import push_by_setting_velocity
from isaaclab.managers import ManagerTermBase, SceneEntityCfg

import himloco_lab.perception  # noqa: F401  makes depth2map importable
from depth2map.footholds import steppable_ground
from depth2map.raycast import Mesh

from . import rewards
from .curriculums import on_terrain
from .rewards import velocity_tracking

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv


def _soles(env: ManagerBasedRLEnv, asset_cfg: SceneEntityCfg, radius: float = 0.022) -> torch.Tensor:
    """Lowest points (num_envs, 4, 3) of the feet in the world, in the order of ``asset_cfg.body_names``."""
    position = env.scene[asset_cfg.name].data.body_pos_w[:, asset_cfg.body_ids].clone()
    position[..., 2] -= radius
    return position


class foot_edge(ManagerTermBase):
    """Feet in contact close to a drop: 1 for a drop within 2.5 cm, 0.5 within 5 cm, summed over the feet, as in START.

    Only lower ground counts. A foot next to the riser of a step stands safely, and hitting the riser has its own penalty.
    """

    def __init__(self, cfg, env: ManagerBasedRLEnv):
        super().__init__(cfg, env)
        self._mesh = Mesh.wrap(env.scene.sensors[cfg.params["sensor_name"]]._ground, str(env.device))
        angle = torch.arange(8, device=env.device) * (torch.pi / 4)
        self._ring = torch.stack((angle.cos(), angle.sin()), dim=-1)

    def __call__(self, env: ManagerBasedRLEnv, sensor_name: str, asset_cfg: SceneEntityCfg, drop: float) -> torch.Tensor:
        soles = _soles(env, asset_cfg)

        def near(radius: float) -> torch.Tensor:
            ground = self._mesh.height(soles[..., None, :2] + radius * self._ring)
            return (ground < soles[..., 2:] - drop).any(-1)

        close = near(0.025)
        share = close + 0.5 * (near(0.05) & ~close)
        return (share * env.scene.sensors[sensor_name].in_contact).sum(dim=1)


class steppable_landing(ManagerTermBase):
    """Tracking times the share of the feet whose last landing was on steppable ground. It is paid until the next step, so
    stepping more often does not pay."""

    def __init__(self, cfg, env: ManagerBasedRLEnv):
        super().__init__(cfg, env)
        self._mesh = Mesh.wrap(env.scene.sensors[cfg.params["sensor_name"]]._ground, str(env.device))
        self._good = torch.zeros(env.num_envs, 4, dtype=torch.bool, device=env.device)
        self._share = {}

    def __call__(
        self,
        env: ManagerBasedRLEnv,
        sensor_name: str,
        asset_cfg: SceneEntityCfg,
        command_name: str,
        tolerance: float,
        max_interval: float,
    ) -> torch.Tensor:
        sensor = env.scene.sensors[sensor_name]
        landed = sensor.step_age < env.step_dt - 1.0e-6
        if landed.any():
            good = steppable_ground(self._mesh.height, _soles(env, asset_cfg)[..., :2])
            self._good = torch.where(landed, good, self._good)
        recent = sensor.step_age <= max_interval
        self._share = {"Diagnostics/steppable_landings": (self._good & recent).sum() / recent.sum().clamp_min(1)}
        return velocity_tracking(env, command_name, tolerance) * (self._good & recent).float().mean(dim=1)

    def reset(self, env_ids=None):
        self._good[slice(None) if env_ids is None else env_ids] = False
        self._env.extras["log"].update(self._share)


def base_height_above_solid_ground(
    env: ManagerBasedRLEnv, target_height: float, sensor_cfg: SceneEntityCfg, hole: float = 0.3
) -> torch.Tensor:
    """``base_height``, but the ground below the base is the mean without the holes in it."""
    robot = env.scene["robot"].data
    ground = env.scene[sensor_cfg.name].data.ray_hits_w[..., 2]
    ground = torch.where(torch.isfinite(ground), ground, -torch.inf)
    top = ground.max(dim=1, keepdim=True).values
    solid = ground > top - hole
    level = torch.where(solid, ground, 0.0).sum(1) / solid.sum(1).clamp_min(1)
    level = torch.where(solid.any(1) & torch.isfinite(level), level, robot.root_pos_w[:, 2] - target_height)
    error = (robot.root_pos_w[:, 2] - level - target_height).square()
    return error * robot.projected_gravity_b[:, 2].neg().clamp(0.0, 0.7) / 0.7


class foot_in_hole(ManagerTermBase):
    """A foot has fallen between the stones or rings. The robot could not climb out again."""

    def __init__(self, cfg, env: ManagerBasedRLEnv):
        super().__init__(cfg, env)
        self._columns = on_terrain(env, cfg.params["terrain_names"])

    def __call__(
        self, env: ManagerBasedRLEnv, terrain_names: list[str], asset_cfg: SceneEntityCfg, depth: float
    ) -> torch.Tensor:
        low = _soles(env, asset_cfg)[..., 2].amin(dim=1) < env.scene.env_origins[:, 2] - depth
        return low & self._columns


class below_ground(ManagerTermBase):
    """The base is more than ``depth`` [m] below the surface of the terrain: the robot has gone through the ground and falls
    without end. It touches nothing, so no other term sees it, and its speed would ruin the critic and the estimator."""

    def __init__(self, cfg, env: ManagerBasedRLEnv):
        super().__init__(cfg, env)
        self._mesh = Mesh.wrap(env.scene.sensors[cfg.params["sensor_name"]]._ground, str(env.device))

    def __call__(self, env: ManagerBasedRLEnv, sensor_name: str, depth: float, top: float = 20.0) -> torch.Tensor:
        base = env.scene["robot"].data.root_pos_w
        ground = self._mesh.height(base[:, :2], top)
        # A ray that hits nothing reports a height above ``top``.
        return (ground <= top) & (base[:, 2] < ground - depth)


def joint_position_penalty(
    env: ManagerBasedRLEnv,
    terrain_names: list[str],
    asset_cfg: SceneEntityCfg,
    stand_still_scale: float,
    foot_sensor_name: str,
) -> torch.Tensor:
    """``rewards.joint_position_penalty``, but on terrain with holes never with the larger scale of a standing robot. On
    stones of equal height it would pull the feet back to the default pose, and so off the stones."""
    usual = rewards.joint_position_penalty(env, asset_cfg, stand_still_scale, foot_sensor_name)
    free = rewards.joint_position_penalty(env, asset_cfg, 1.0, foot_sensor_name)
    return torch.where(on_terrain(env, terrain_names), free, usual)


def hip_deviation(
    env: ManagerBasedRLEnv,
    terrain_names: list[str],
    hole_free_angle: float,
    command_name: str,
    asset_cfg: SceneEntityCfg,
    free_angle: float,
    free_angle_per_speed: float,
) -> torch.Tensor:
    """``rewards.hip_deviation``, with a wider free range on terrain with holes, where the feet have to go to the side."""
    usual = rewards.hip_deviation(env, command_name, asset_cfg, free_angle, free_angle_per_speed)
    wide = rewards.hip_deviation(env, command_name, asset_cfg, hole_free_angle, free_angle_per_speed)
    return torch.where(on_terrain(env, terrain_names), wide, usual)


def push_robots(
    env: ManagerBasedRLEnv,
    env_ids: torch.Tensor,
    terrain_names: list[str],
    hole_scale: float,
    velocity_range: dict[str, tuple[float, float]],
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
):
    """``push_by_setting_velocity``, weaker by ``hole_scale`` on terrain with holes, where there is no room for a step to
    the side."""
    holes = on_terrain(env, terrain_names)[env_ids]
    for ids, scale in ((env_ids[~holes], 1.0), (env_ids[holes], hole_scale)):
        if len(ids) > 0:
            scaled = {k: (scale * low, scale * high) for k, (low, high) in velocity_range.items()}
            push_by_setting_velocity(env, ids, scaled, asset_cfg)
