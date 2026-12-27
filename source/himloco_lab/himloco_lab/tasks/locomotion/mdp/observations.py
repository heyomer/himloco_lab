from __future__ import annotations

import torch
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv
    from isaaclab.managers import SceneEntityCfg
    from isaaclab.assets import Articulation, RigidObject
    from isaaclab.sensors import RayCaster

    from himloco_lab.sensors import Go2FootSensor


def base_external_force(
    env: ManagerBasedRLEnv,
    asset_cfg: SceneEntityCfg,
) -> torch.Tensor:
    """observe external force applied on the base"""
    asset: Articulation = env.scene[asset_cfg.name]
    # shape: (num_envs, 3)
    if not hasattr(asset, "permanent_wrench_composer"):  # Isaac Lab before 2.3.2
        return asset._external_force_b[:, asset_cfg.body_ids, :].squeeze(1).clone()
    return asset.permanent_wrench_composer.composed_force_as_torch[:, asset_cfg.body_ids, :].squeeze(1).clone()


def height_scan_clip(
    env: ManagerBasedRLEnv, 
    sensor_cfg: SceneEntityCfg,
    clip: tuple[float, float] = (-1.0, 1.0), 
    offset: float = 0.5) -> torch.Tensor:
    """Height scan from the given sensor w.r.t. the sensor's frame.

    The provided offset (Defaults to 0.5) is subtracted from the returned values.
    """
    # extract the used quantities (to enable type-hinting)
    sensor: RayCaster = env.scene.sensors[sensor_cfg.name]
    # height scan: height = sensor_height - hit_point_z - offset
    height = sensor.data.pos_w[:, 2].unsqueeze(1) - sensor.data.ray_hits_w[..., 2] - offset
    return torch.clip(height, clip[0], clip[1])


FOOT_HEIGHT_SCALE = 10.0
"""3 cm becomes 0.3. An error of 1 cm then counts as much as 5 cm/s of base velocity, which is scaled by 2."""


def foot_state(env: ManagerBasedRLEnv, sensor_name: str) -> torch.Tensor:
    """Height above the ground, contact and vertical speed of the four feet, normalized. Shape is (num_envs, 12).

    These are the targets of the estimator, see ``rsl_rl/modules/him_estimator.py``.
    """
    sensor: Go2FootSensor = env.scene.sensors[sensor_name]
    height = sensor.height.clamp(0.0, 0.3) * FOOT_HEIGHT_SCALE
    return torch.cat((height, sensor.in_contact.float(), sensor.velocity_z.clamp(-3.0, 3.0)), dim=1)


def last_step(env: ManagerBasedRLEnv, sensor_name: str, max_interval: float) -> torch.Tensor:
    """What the quiet walking rewards remember about the last step of each foot, normalized. Shape is (num_envs, 16).

    Landing speed, impact force, swing height and time since the landing.
    """
    sensor: Go2FootSensor = env.scene.sensors[sensor_name]
    return torch.cat(
        (
            sensor.landing_speed.clamp(max=3.0),
            sensor.impact_force.clamp(max=300.0) / 100.0,
            sensor.swing_height.clamp(max=0.3) * FOOT_HEIGHT_SCALE,
            sensor.step_age.clamp(max=max_interval) / max_interval,
        ),
        dim=1,
    )
