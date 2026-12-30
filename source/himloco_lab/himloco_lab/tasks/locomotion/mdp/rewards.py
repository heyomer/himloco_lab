from __future__ import annotations

import torch
from typing import TYPE_CHECKING

import isaaclab.utils.math as math_utils
from isaaclab.assets import Articulation, RigidObject
from isaaclab.managers import SceneEntityCfg
from isaaclab.sensors import ContactSensor, RayCaster
from isaaclab.managers import ManagerTermBase
from isaaclab.managers import RewardTermCfg as RewTerm


if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv
    from himloco_lab.envs import HimlocoManagerBasedRLEnv
    from himloco_lab.sensors import Go2FootSensor

STAND_THRESHOLD = 0.0999
"""Commands with a smaller norm (vx, vy, yaw rate) are standing commands. The smallest walking command is 0.1."""


def is_standing_command(env: ManagerBasedRLEnv, command_name: str = "base_velocity") -> torch.Tensor:
    return torch.linalg.vector_norm(env.command_manager.get_command(command_name)[:, :3], dim=1) < STAND_THRESHOLD


"""
Joint penalties.
"""


def energy(env: ManagerBasedRLEnv, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")) -> torch.Tensor:
    """Penalize the energy used by the robot's joints."""
    asset: Articulation = env.scene[asset_cfg.name]

    qvel = asset.data.joint_vel[:, asset_cfg.joint_ids]
    qfrc = asset.data.applied_torque[:, asset_cfg.joint_ids]
    return torch.sum(torch.abs(qvel) * torch.abs(qfrc), dim=-1)


def stand_still(
    env: ManagerBasedRLEnv, command_name: str = "base_velocity", asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")
) -> torch.Tensor:
    asset: Articulation = env.scene[asset_cfg.name]

    reward = torch.sum(torch.abs(asset.data.joint_pos - asset.data.default_joint_pos), dim=1)
    cmd_norm = torch.norm(env.command_manager.get_command(command_name), dim=1)
    return reward * (cmd_norm < 0.1)


"""
Robot.
"""


def orientation_l2(
    env: ManagerBasedRLEnv, desired_gravity: list[float], asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")
) -> torch.Tensor:
    """Reward the agent for aligning its gravity with the desired gravity vector using L2 squared kernel."""
    # extract the used quantities (to enable type-hinting)
    asset: RigidObject = env.scene[asset_cfg.name]

    desired_gravity = torch.tensor(desired_gravity, device=env.device)
    cos_dist = torch.sum(asset.data.projected_gravity_b * desired_gravity, dim=-1)  # cosine distance
    normalized = 0.5 * cos_dist + 0.5  # map from [-1, 1] to [0, 1]
    return torch.square(normalized)


def upward(env: ManagerBasedRLEnv, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")) -> torch.Tensor:
    """Penalize z-axis base linear velocity using L2 squared kernel."""
    # extract the used quantities (to enable type-hinting)
    asset: RigidObject = env.scene[asset_cfg.name]
    reward = torch.square(1 - asset.data.projected_gravity_b[:, 2])
    return reward


def joint_position_penalty(
    env: ManagerBasedRLEnv,
    asset_cfg: SceneEntityCfg,
    stand_still_scale: float,
    foot_sensor_name: str,
    max_ground_step: float = 0.03,
) -> torch.Tensor:
    """Penalize the distance to the default pose, more while the robot is told to stand on flat ground.

    The larger scale does not depend on the speed of the base: in unitree_rl_lab e17 swayed just fast enough to escape it.
    On stairs the default pose does not fit the ground and the larger scale would push a standing robot to move its feet,
    so it only applies where the ground below the feet differs by less than ``max_ground_step``.
    """
    asset: Articulation = env.scene[asset_cfg.name]
    ground_z = env.scene.sensors[foot_sensor_name].ground_z
    flat = (ground_z.amax(dim=1) - ground_z.amin(dim=1)) < max_ground_step
    error = asset.data.joint_pos[:, asset_cfg.joint_ids] - asset.data.default_joint_pos[:, asset_cfg.joint_ids]
    scale = torch.where(is_standing_command(env) & flat, stand_still_scale, 1.0)
    return scale * torch.linalg.vector_norm(error, dim=1)


def hip_deviation(
    env: ManagerBasedRLEnv,
    command_name: str,
    asset_cfg: SceneEntityCfg,
    free_angle: float,
    free_angle_per_speed: float,
    yaw_arm: float = 0.2,
) -> torch.Tensor:
    """Sum of the squared hip angles from the default pose beyond a free range, for every command, as in e24 of
    unitree_rl_lab.

    The free range grows with the lateral speed that the command asks from the feet, where the hips have to move.
    ``yaw_arm`` is the distance of the feet from the base center that turns the yaw rate into a lateral speed [m].
    """
    command = env.command_manager.get_command(command_name)
    robot = env.scene[asset_cfg.name].data
    deviation = robot.joint_pos[:, asset_cfg.joint_ids] - robot.default_joint_pos[:, asset_cfg.joint_ids]
    free = free_angle + free_angle_per_speed * (command[:, 1].abs() + yaw_arm * command[:, 2].abs())
    return (deviation.abs() - free.unsqueeze(1)).clamp_min(0.0).square().sum(dim=1)


class BoundedActionRate(ManagerTermBase):
    """Squared action change of each robot with an upper bound. The statistics are logged before the bound."""

    def __init__(self, cfg: RewTerm, env: ManagerBasedRLEnv):
        super().__init__(cfg, env)
        self._diagnostics = {}

    def __call__(self, env: ManagerBasedRLEnv, max_penalty: float) -> torch.Tensor:
        raw = (env.action_manager.action - env.action_manager.prev_action).square().sum(dim=1)
        self._diagnostics = {
            "Diagnostics/action_rate_raw": raw.mean(),
            "Diagnostics/action_rate_bounded_share": (raw > max_penalty).float().mean(),
        }
        # Keep non-finite values, so that invalid actions are not silently hidden.
        return torch.where(torch.isfinite(raw), raw.clamp_max(max_penalty), raw)

    def reset(self, env_ids=None):
        # Isaac Lab creates a new log dict at every reset.
        self._env.extras["log"].update(self._diagnostics)


def smoothness(env: HimlocoManagerBasedRLEnv) -> torch.Tensor:
    """Penalize the rate of change of the actions using L2 squared kernel."""
    return torch.sum(torch.square(env.action_manager.action - env.action_manager.prev_action*2 + env.pre_pre_action), dim=1)

"""
Feet rewards.
"""


def feet_stumble(env: ManagerBasedRLEnv, sensor_cfg: SceneEntityCfg) -> torch.Tensor:
    # extract the used quantities (to enable type-hinting)
    contact_sensor: ContactSensor = env.scene.sensors[sensor_cfg.name]
    forces_z = torch.abs(contact_sensor.data.net_forces_w[:, sensor_cfg.body_ids, 2])
    forces_xy = torch.linalg.norm(contact_sensor.data.net_forces_w[:, sensor_cfg.body_ids, :2], dim=2)
    # Penalize feet hitting vertical surfaces
    reward = torch.any(forces_xy > 5 * forces_z, dim=1).float()
    return reward


def feet_height_body(
    env: ManagerBasedRLEnv,
    asset_cfg: SceneEntityCfg,
    target_height: float,
    command_name: str|None = None,
) -> torch.Tensor:
    """Reward the swinging feet for clearing a specified height off the ground"""
    asset: RigidObject = env.scene[asset_cfg.name]
    cur_footpos_translated = asset.data.body_pos_w[:, asset_cfg.body_ids, :] - asset.data.root_pos_w[:, :].unsqueeze(1)
    footpos_in_body_frame = torch.zeros(env.num_envs, len(asset_cfg.body_ids), 3, device=env.device)
    cur_footvel_translated = asset.data.body_lin_vel_w[:, asset_cfg.body_ids, :] - asset.data.root_lin_vel_w[
        :, :
    ].unsqueeze(1)
    footvel_in_body_frame = torch.zeros(env.num_envs, len(asset_cfg.body_ids), 3, device=env.device)
    for i in range(len(asset_cfg.body_ids)):
        footpos_in_body_frame[:, i, :] = math_utils.quat_apply_inverse(
            asset.data.root_quat_w, cur_footpos_translated[:, i, :]
        )
        footvel_in_body_frame[:, i, :] = math_utils.quat_apply_inverse(
            asset.data.root_quat_w, cur_footvel_translated[:, i, :]
        )
    foot_z_target_error = torch.square(footpos_in_body_frame[:, :, 2] - target_height).view(env.num_envs, -1)
    foot_leteral_vel = torch.sqrt(torch.sum(torch.square(footvel_in_body_frame[:, :, :2]), dim=2)).view(env.num_envs, -1)
    reward = torch.sum(foot_z_target_error * foot_leteral_vel, dim=1)
    if command_name is not None:
        reward *= torch.linalg.norm(env.command_manager.get_command(command_name), dim=1) > 0.1
    return reward


def foot_clearance_reward(
    env: ManagerBasedRLEnv, asset_cfg: SceneEntityCfg, target_height: float, std: float, tanh_mult: float
) -> torch.Tensor:
    """Reward the swinging feet for clearing a specified height off the ground"""
    asset: RigidObject = env.scene[asset_cfg.name]
    foot_z_target_error = torch.square(asset.data.body_pos_w[:, asset_cfg.body_ids, 2] - target_height)
    foot_velocity_tanh = torch.tanh(tanh_mult * torch.norm(asset.data.body_lin_vel_w[:, asset_cfg.body_ids, :2], dim=2))
    reward = foot_z_target_error * foot_velocity_tanh
    return torch.exp(-torch.sum(reward, dim=1) / std)


def feet_too_near(
    env: ManagerBasedRLEnv, threshold: float = 0.2, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")
) -> torch.Tensor:
    asset: Articulation = env.scene[asset_cfg.name]
    feet_pos = asset.data.body_pos_w[:, asset_cfg.body_ids, :]
    distance = torch.norm(feet_pos[:, 0] - feet_pos[:, 1], dim=-1)
    return (threshold - distance).clamp(min=0)


def feet_contact_without_cmd(
    env: ManagerBasedRLEnv, sensor_cfg: SceneEntityCfg, command_name: str = "base_velocity"
) -> torch.Tensor:
    """
    Reward for feet contact when the command is zero.
    """
    # asset: Articulation = env.scene[asset_cfg.name]
    contact_sensor: ContactSensor = env.scene.sensors[sensor_cfg.name]
    is_contact = contact_sensor.data.current_contact_time[:, sensor_cfg.body_ids] > 0

    command_norm = torch.norm(env.command_manager.get_command(command_name), dim=1)
    reward = torch.sum(is_contact, dim=-1).float()
    return reward * (command_norm < 0.1)


def air_time_variance_penalty(env: ManagerBasedRLEnv, sensor_cfg: SceneEntityCfg) -> torch.Tensor:
    """Penalize variance in the amount of time each foot spends in the air/on the ground relative to each other"""
    # extract the used quantities (to enable type-hinting)
    contact_sensor: ContactSensor = env.scene.sensors[sensor_cfg.name]
    if contact_sensor.cfg.track_air_time is False:
        raise RuntimeError("Activate ContactSensor's track_air_time!")
    # compute the reward
    last_air_time = contact_sensor.data.last_air_time[:, sensor_cfg.body_ids]
    last_contact_time = contact_sensor.data.last_contact_time[:, sensor_cfg.body_ids]
    return torch.var(torch.clip(last_air_time, max=0.5), dim=1) + torch.var(
        torch.clip(last_contact_time, max=0.5), dim=1
    )
    
def base_height(
    env: ManagerBasedRLEnv,
    target_height: float,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    sensor_cfg: SceneEntityCfg | None = None,
) -> torch.Tensor:
    """Penalize asset height from its target using L2 squared kernel.

    Note:
        For flat terrain, target height is in the world frame. For rough terrain,
        sensor readings can adjust the target height to account for the terrain.
    """
    # extract the used quantities (to enable type-hinting)
    asset: RigidObject = env.scene[asset_cfg.name]
    if sensor_cfg is not None:
        sensor: RayCaster = env.scene[sensor_cfg.name]
        # Adjust the target height using the sensor data
        ray_hits = sensor.data.ray_hits_w[..., 2]
        
        # Replace invalid values (NaN, Inf, too large) with NaN for masked mean
        valid_mask = ~torch.isnan(ray_hits) & ~torch.isinf(ray_hits) & (torch.abs(ray_hits) < 1e6)
        ray_hits_masked = torch.where(valid_mask, ray_hits, torch.tensor(float('nan'), device=ray_hits.device))
        
        # Compute mean ignoring NaN (i.e., ignoring invalid points)
        # nanmean computes mean per environment, automatically ignoring NaN values
        adjusted_heights = torch.nanmean(ray_hits_masked, dim=1)
        
        # For environments where ALL points are invalid, nanmean returns NaN
        # Replace these with current robot height
        all_invalid_mask = torch.isnan(adjusted_heights)
        if all_invalid_mask.any():
            invalid_env_count = all_invalid_mask.sum().item()
            total_invalid_points = (~valid_mask).sum().item()
            print(f"[WARNING] base_height - {invalid_env_count} envs with all invalid points, total invalid: {total_invalid_points}/{ray_hits.numel()} ({total_invalid_points/ray_hits.numel():.2%})")
            adjusted_heights[all_invalid_mask] = asset.data.root_link_pos_w[all_invalid_mask, 2] - target_height
        
        adjusted_target_height = target_height + adjusted_heights
    else:
        # Use the provided target height directly for flat terrain
        adjusted_target_height = target_height
    # Compute the L2 squared penalty
    reward = torch.square(asset.data.root_pos_w[:, 2] - adjusted_target_height)
    reward *= torch.clamp(-env.scene["robot"].data.projected_gravity_b[:, 2], 0, 0.7) / 0.7
    return reward


"""
Quiet walking rewards.

All of them are multiplied by velocity tracking, so a robot that stands still or ignores the command loses the reward
instead of avoiding a cost. They read the last step of each foot from the Go2FootSensor.
"""


def lin_vel_xy_error(env: ManagerBasedRLEnv, command_name: str) -> torch.Tensor:
    """Distance between the commanded and the actual horizontal velocity [m/s].

    Unlike exp(-error^2 / tolerance), it does not get flat close to the command.
    """
    command = env.command_manager.get_command(command_name)
    return torch.linalg.vector_norm(command[:, :2] - env.scene["robot"].data.root_lin_vel_b[:, :2], dim=1)


def ang_vel_z_error(env: ManagerBasedRLEnv, command_name: str) -> torch.Tensor:
    """Distance between the commanded and the actual yaw rate [rad/s]."""
    command = env.command_manager.get_command(command_name)
    return (command[:, 2] - env.scene["robot"].data.root_ang_vel_b[:, 2]).abs()


def on_flat_ground(env: ManagerBasedRLEnv, scanner_name: str, max_step: float) -> torch.Tensor:
    """Whether the whole area of the height scanner differs by less than max_step, so also the ground ahead."""
    heights = env.scene.sensors[scanner_name].data.ray_hits_w[..., 2]
    return (heights.amax(dim=1) - heights.amin(dim=1)) < max_step  # False if a ray misses the ground


def flat_lin_vel_z_l2(env: ManagerBasedRLEnv, scanner_name: str, max_step: float) -> torch.Tensor:
    """Squared vertical speed of the base on flat ground. On stairs the base has to move up and down."""
    vertical = env.scene["robot"].data.root_lin_vel_b[:, 2]
    return vertical.square() * on_flat_ground(env, scanner_name, max_step)


def flat_ang_vel_xy_l2(env: ManagerBasedRLEnv, scanner_name: str, max_step: float) -> torch.Tensor:
    """Squared roll and pitch rate of the base on flat ground."""
    rates = env.scene["robot"].data.root_ang_vel_b[:, :2]
    return rates.square().sum(dim=1) * on_flat_ground(env, scanner_name, max_step)


def flat_foot_reach(
    env: ManagerBasedRLEnv,
    command_name: str,
    scanner_name: str,
    max_step: float,
    asset_cfg: SceneEntityCfg,
    default_positions: list[tuple[float, float]],
    free_distance: float,
    free_time: float,
) -> torch.Tensor:
    """Squared distance that the feet go too far to the front or back on flat ground, summed over the feet [m^2].

    Without it, the robot lifts its feet with the thighs, which also swings them 10 cm forward while it turns in place.

    Args:
        default_positions: x and y of each foot in the base frame in the default pose, in the order of asset_cfg.
        free_distance: Always allowed distance from the default x [m].
        free_time: Additional distance per speed that the command asks from the foot along x [s].
    """
    robot: Articulation = env.scene[asset_cfg.name]
    offset = robot.data.body_pos_w[:, asset_cfg.body_ids] - robot.data.root_pos_w.unsqueeze(1)
    quat = robot.data.root_quat_w.unsqueeze(1).expand(-1, offset.shape[1], -1)
    x = math_utils.quat_apply_inverse(quat.reshape(-1, 4), offset.reshape(-1, 3)).view_as(offset)[..., 0]
    default = torch.tensor(default_positions, device=env.device)
    command = env.command_manager.get_command(command_name)
    speed = (command[:, 0:1] - command[:, 2:3] * default[:, 1]).abs()
    excess = ((x - default[:, 0]).abs() - free_distance - free_time * speed).clamp_min(0.0)
    return excess.square().sum(dim=1) * on_flat_ground(env, scanner_name, max_step)


def velocity_tracking(env: ManagerBasedRLEnv, command_name: str, tolerance: float) -> torch.Tensor:
    """1 for perfect tracking, 0 for standing still under a clear command, always 0 for a standing command.

    The smaller of two scores: the error relative to the command, and exp(-error^2 / tolerance) as in the tracking
    rewards. The first one is strict at low speed, the second one at high speed.
    """
    command = env.command_manager.get_command(command_name)
    robot = env.scene["robot"].data
    xy_error = torch.linalg.vector_norm(command[:, :2] - robot.root_lin_vel_b[:, :2], dim=1)
    yaw_error = (command[:, 2] - robot.root_ang_vel_b[:, 2]).abs()
    # The floors keep the natural sway of the base from dominating small commands. With 0.2 for yaw, the sway of the base
    # and not the speed decided the score in half of the time.
    xy_scale = torch.linalg.vector_norm(command[:, :2], dim=1).clamp_min(0.2)
    yaw_scale = command[:, 2].abs().clamp_min(0.5)
    relative = (1.0 - torch.maximum(xy_error / xy_scale, yaw_error / yaw_scale)).clamp_min(0.0)
    absolute = torch.exp(-torch.maximum(xy_error, yaw_error).square() / tolerance)
    return torch.minimum(relative, absolute) * ~is_standing_command(env, command_name)


def foot_lift(
    env: ManagerBasedRLEnv,
    sensor_name: str,
    command_name: str,
    tolerance: float,
    min_height: float,
    max_interval: float,
) -> torch.Tensor:
    """Tracking times the share of min_height that each foot reached in its last step, averaged over the feet.

    The height is counted from the highest ground below the foot during the swing. A foot without a step in the last
    max_interval seconds counts as zero.
    """
    sensor: Go2FootSensor = env.scene.sensors[sensor_name]
    score = (sensor.swing_height / min_height).clamp(0.0, 1.0) * (sensor.step_age <= max_interval)
    return velocity_tracking(env, command_name, tolerance) * score.mean(dim=1)


def soft_impact(
    env: ManagerBasedRLEnv,
    sensor_name: str,
    command_name: str,
    tolerance: float,
    force_scale: float,
    max_interval: float,
) -> torch.Tensor:
    """Tracking times 1 / (1 + (impact force / force_scale)^4) of the last step, averaged over the feet."""
    sensor: Go2FootSensor = env.scene.sensors[sensor_name]
    score = (sensor.step_age <= max_interval) / (1.0 + (sensor.impact_force / force_scale).pow(4))
    return velocity_tracking(env, command_name, tolerance) * score.mean(dim=1)


class soft_landing(ManagerTermBase):
    """Tracking times 1 / (1 + (landing speed / speed_scale)^2) of the last step, averaged over the feet.

    The score is paid until the next step, so stepping less often does not pay.
    """

    def __init__(self, cfg: RewTerm, env: ManagerBasedRLEnv):
        super().__init__(cfg, env)
        self._diagnostics = {}

    def __call__(
        self,
        env: ManagerBasedRLEnv,
        sensor_name: str,
        command_name: str,
        tolerance: float,
        speed_scale: float,
        max_interval: float,
    ) -> torch.Tensor:
        sensor: Go2FootSensor = env.scene.sensors[sensor_name]
        recent = sensor.step_age <= max_interval
        count = recent.sum().clamp_min(1)
        self._diagnostics = {
            "Diagnostics/landing_speed": (sensor.landing_speed * recent).sum() / count,
            "Diagnostics/swing_height": (sensor.swing_height * recent).sum() / count,
            "Diagnostics/impact_force": (sensor.impact_force * recent).sum() / count,
        }
        score = recent / (1.0 + (sensor.landing_speed / speed_scale).square())
        return velocity_tracking(env, command_name, tolerance) * score.mean(dim=1)

    def reset(self, env_ids=None):
        self._env.extras["log"].update(self._diagnostics)


def _step_excess(
    sensor: Go2FootSensor, value: torch.Tensor, free: float, full: float, max_interval: float
) -> torch.Tensor:
    """0 up to free, 1 from full on and linear in between, for the last step of each foot, averaged over the feet."""
    excess = ((value - free) / (full - free)).clamp(0.0, 1.0)
    return (excess * (sensor.step_age <= max_interval)).mean(dim=1)


def landing_speed_penalty(
    env: ManagerBasedRLEnv, sensor_name: str, free: float, full: float, max_interval: float
) -> torch.Tensor:
    """Landing speed of the last step above free, from 0 to 1, as in e27 of unitree_rl_lab.

    Does not depend on velocity tracking. It is capped, so that even the hardest steps cost less than standing still
    loses.
    """
    sensor: Go2FootSensor = env.scene.sensors[sensor_name]
    return _step_excess(sensor, sensor.landing_speed, free, full, max_interval)


def impact_force_penalty(
    env: ManagerBasedRLEnv, sensor_name: str, free: float, full: float, max_interval: float
) -> torch.Tensor:
    """Peak impact force of the last step above free, from 0 to 1. Capped like landing_speed_penalty."""
    sensor: Go2FootSensor = env.scene.sensors[sensor_name]
    return _step_excess(sensor, sensor.impact_force, free, full, max_interval)


"""
Feet Gait rewards.
"""


def feet_gait(
    env: ManagerBasedRLEnv,
    period: float,
    offset: list[float],
    sensor_cfg: SceneEntityCfg,
    threshold: float = 0.5,
    command_name=None,
) -> torch.Tensor:
    contact_sensor: ContactSensor = env.scene.sensors[sensor_cfg.name]
    is_contact = contact_sensor.data.current_contact_time[:, sensor_cfg.body_ids] > 0

    global_phase = ((env.episode_length_buf * env.step_dt) % period / period).unsqueeze(1)
    phases = []
    for offset_ in offset:
        phase = (global_phase + offset_) % 1.0
        phases.append(phase)
    leg_phase = torch.cat(phases, dim=-1)

    reward = torch.zeros(env.num_envs, dtype=torch.float, device=env.device)
    for i in range(len(sensor_cfg.body_ids)):
        is_stance = leg_phase[:, i] < threshold
        reward += ~(is_stance ^ is_contact[:, i])

    if command_name is not None:
        cmd_norm = torch.norm(env.command_manager.get_command(command_name), dim=1)
        reward *= cmd_norm > 0.1
    return reward


class GaitReward(ManagerTermBase):
    """Gait enforcing reward term for quadrupeds.

    This reward penalizes contact timing differences between selected foot pairs defined in :attr:`synced_feet_pair_names`
    to bias the policy towards a desired gait, i.e trotting, bounding, or pacing. Note that this reward is only for
    quadrupedal gaits with two pairs of synchronized feet.
    """

    def __init__(self, cfg: RewTerm, env: ManagerBasedRLEnv):
        """Initialize the term.

        Args:
            cfg: The configuration of the reward.
            env: The RL environment instance.
        """
        super().__init__(cfg, env)
        self.std: float = cfg.params["std"]
        self.command_name: str = cfg.params["command_name"]
        self.max_err: float = cfg.params["max_err"]
        self.velocity_threshold: float = cfg.params["velocity_threshold"]
        self.command_threshold: float = cfg.params["command_threshold"]
        self.contact_sensor: ContactSensor = env.scene.sensors[cfg.params["sensor_cfg"].name]
        self.asset: Articulation = env.scene[cfg.params["asset_cfg"].name]
        # match foot body names with corresponding foot body ids
        synced_feet_pair_names = cfg.params["synced_feet_pair_names"]
        if (
            len(synced_feet_pair_names) != 2
            or len(synced_feet_pair_names[0]) != 2
            or len(synced_feet_pair_names[1]) != 2
        ):
            raise ValueError("This reward only supports gaits with two pairs of synchronized feet, like trotting.")
        synced_feet_pair_0 = self.contact_sensor.find_bodies(synced_feet_pair_names[0])[0]
        synced_feet_pair_1 = self.contact_sensor.find_bodies(synced_feet_pair_names[1])[0]
        self.synced_feet_pairs = [synced_feet_pair_0, synced_feet_pair_1]

    def __call__(
        self,
        env: ManagerBasedRLEnv,
        std: float,
        command_name: str,
        max_err: float,
        velocity_threshold: float,
        command_threshold: float,
        synced_feet_pair_names,
        asset_cfg: SceneEntityCfg,
        sensor_cfg: SceneEntityCfg,
    ) -> torch.Tensor:
        """Compute the reward.

        This reward is defined as a multiplication between six terms where two of them enforce pair feet
        being in sync and the other four rewards if all the other remaining pairs are out of sync

        Args:
            env: The RL environment instance.
        Returns:
            The reward value.
        """
        # for synchronous feet, the contact (air) times of two feet should match
        sync_reward_0 = self._sync_reward_func(self.synced_feet_pairs[0][0], self.synced_feet_pairs[0][1])
        sync_reward_1 = self._sync_reward_func(self.synced_feet_pairs[1][0], self.synced_feet_pairs[1][1])
        sync_reward = sync_reward_0 * sync_reward_1
        # for asynchronous feet, the contact time of one foot should match the air time of the other one
        async_reward_0 = self._async_reward_func(self.synced_feet_pairs[0][0], self.synced_feet_pairs[1][0])
        async_reward_1 = self._async_reward_func(self.synced_feet_pairs[0][1], self.synced_feet_pairs[1][1])
        async_reward_2 = self._async_reward_func(self.synced_feet_pairs[0][0], self.synced_feet_pairs[1][1])
        async_reward_3 = self._async_reward_func(self.synced_feet_pairs[1][0], self.synced_feet_pairs[0][1])
        async_reward = async_reward_0 * async_reward_1 * async_reward_2 * async_reward_3
        # only enforce gait if cmd > 0
        cmd = torch.linalg.norm(env.command_manager.get_command(self.command_name), dim=1)
        body_vel = torch.linalg.norm(self.asset.data.root_com_lin_vel_b[:, :2], dim=1)
        reward = torch.where(
            torch.logical_or(cmd > self.command_threshold, body_vel > self.velocity_threshold),
            sync_reward * async_reward,
            0.0,
        )
        reward *= torch.clamp(-env.scene["robot"].data.projected_gravity_b[:, 2], 0, 0.7) / 0.7
        return reward
    """
    Helper functions.
    """

    def _sync_reward_func(self, foot_0: int, foot_1: int) -> torch.Tensor:
        """Reward synchronization of two feet."""
        air_time = self.contact_sensor.data.current_air_time
        contact_time = self.contact_sensor.data.current_contact_time
        # penalize the difference between the most recent air time and contact time of synced feet pairs.
        se_air = torch.clip(torch.square(air_time[:, foot_0] - air_time[:, foot_1]), max=self.max_err**2)
        se_contact = torch.clip(torch.square(contact_time[:, foot_0] - contact_time[:, foot_1]), max=self.max_err**2)
        return torch.exp(-(se_air + se_contact) / self.std)

    def _async_reward_func(self, foot_0: int, foot_1: int) -> torch.Tensor:
        """Reward anti-synchronization of two feet."""
        air_time = self.contact_sensor.data.current_air_time
        contact_time = self.contact_sensor.data.current_contact_time
        # penalize the difference between opposing contact modes air time of feet 1 to contact time of feet 2
        # and contact time of feet 1 to air time of feet 2) of feet pairs that are not in sync with each other.
        se_act_0 = torch.clip(torch.square(air_time[:, foot_0] - contact_time[:, foot_1]), max=self.max_err**2)
        se_act_1 = torch.clip(torch.square(contact_time[:, foot_0] - air_time[:, foot_1]), max=self.max_err**2)
        return torch.exp(-(se_act_0 + se_act_1) / self.std)

"""
Other rewards.
"""


def joint_mirror(env: ManagerBasedRLEnv, asset_cfg: SceneEntityCfg, mirror_joints: list[list[str]]) -> torch.Tensor:
    # extract the used quantities (to enable type-hinting)
    asset: Articulation = env.scene[asset_cfg.name]
    if not hasattr(env, "joint_mirror_joints_cache") or env.joint_mirror_joints_cache is None:
        # Cache joint positions for all pairs
        env.joint_mirror_joints_cache = [
            [asset.find_joints(joint_name) for joint_name in joint_pair] for joint_pair in mirror_joints
        ]
    reward = torch.zeros(env.num_envs, device=env.device)
    # Iterate over all joint pairs
    for joint_pair in env.joint_mirror_joints_cache:
        # Calculate the difference for each pair and add to the total reward
        reward += torch.sum(
            torch.square(asset.data.joint_pos[:, joint_pair[0][0]] - asset.data.joint_pos[:, joint_pair[1][0]]),
            dim=-1,
        )
    reward *= 1 / len(mirror_joints) if len(mirror_joints) > 0 else 0
    return reward
