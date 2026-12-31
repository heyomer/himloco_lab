"""Rewards and terminations of p01 for the places where the feet stand."""

from __future__ import annotations

import torch
from typing import TYPE_CHECKING

from isaaclab.managers import ManagerTermBase, SceneEntityCfg

import himloco_lab.perception  # noqa: F401  makes depth2map importable
from depth2map.footholds import steppable_ground
from depth2map.raycast import Mesh

from .curriculums import _terrain_column_names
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
        names = _terrain_column_names(env) or []
        columns = torch.tensor([name in cfg.params["terrain_names"] for name in names], device=env.device)
        if not columns.any():
            raise ValueError(f"None of {cfg.params['terrain_names']} is in the terrain.")
        self._columns = columns

    def __call__(
        self, env: ManagerBasedRLEnv, terrain_names: list[str], asset_cfg: SceneEntityCfg, depth: float
    ) -> torch.Tensor:
        low = _soles(env, asset_cfg)[..., 2].amin(dim=1) < env.scene.env_origins[:, 2] - depth
        return low & self._columns[env.scene.terrain.terrain_types]
