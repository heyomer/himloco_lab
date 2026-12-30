"""Velocity commands drawn from five kinds of motion, so that turning in place and standing are trained often."""

from __future__ import annotations

import torch
from collections.abc import Sequence
from dataclasses import MISSING
from typing import TYPE_CHECKING

import isaaclab.utils.math as math_utils
from isaaclab.envs.mdp import UniformVelocityCommand, UniformVelocityCommandCfg
from isaaclab.utils import configclass

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedEnv

STAND, TURN, HEADING, ARC, OMNI = range(5)


class MixedVelocityCommand(UniformVelocityCommand):
    """Each command is one of:

    - stand: zero command.
    - turn: turn in place at a constant yaw rate.
    - heading: walk forward while the yaw rate steers towards a random heading, as in HIMLoco.
    - arc: walk forward while turning at a constant yaw rate.
    - omni: backwards, sideways and diagonal walking.

    ``vx_limit`` and ``yaw_limit`` are the current upper limits of the heading and turn commands. The curriculum
    raises them, see ``command_limits`` in curriculums.py. The term also measures, for each robot and episode, how far
    it was asked to walk with heading commands and how far it got, for the terrain curriculum.
    """

    cfg: MixedVelocityCommandCfg

    def __init__(self, cfg: MixedVelocityCommandCfg, env: ManagerBasedEnv):
        super().__init__(cfg, env)
        self.kind = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)
        self.vx_limit = cfg.start_vx_limit
        self.yaw_limit = cfg.start_yaw_limit
        self._shares = torch.tensor([cfg.stand, cfg.turn, cfg.heading, cfg.arc, cfg.omni], device=self.device)
        # Terrain curriculum, for the current episode.
        self.commanded_distance = torch.zeros(self.num_envs, device=self.device)
        self.walked_distance = torch.zeros(self.num_envs, device=self.device)
        self.farthest = torch.zeros(self.num_envs, device=self.device)
        # Limit curriculum, for the current command: commanded and achieved motion along the command.
        self._asked = torch.zeros(self.num_envs, device=self.device)
        self._done = torch.zeros(self.num_envs, device=self.device)
        self._elapsed = torch.zeros(self.num_envs, device=self.device)
        # Sum of the achieved shares and number of commands since the last curriculum update, for (heading, turn).
        self.achieved = torch.zeros(2, device=self.device)
        self.finished = torch.zeros(2, device=self.device)
        self.counts_for_limits = torch.ones(self.num_envs, dtype=torch.bool, device=self.device)

    def __str__(self) -> str:
        shares = dict(zip(("stand", "turn", "heading", "arc", "omni"), self._shares.tolist()))
        return f"MixedVelocityCommand:\n\tShares: {shares}\n\tResampling time: {self.cfg.resampling_time_range}\n"

    def reset(self, env_ids: Sequence[int] | None = None) -> dict[str, float]:
        extras = super().reset(env_ids)
        ids = slice(None) if env_ids is None else env_ids
        for buffer in (self.commanded_distance, self.walked_distance, self.farthest):
            buffer[ids] = 0.0
        return extras

    def _update_metrics(self):
        super()._update_metrics()
        dt = self._env.step_dt
        vx = self.robot.data.root_lin_vel_b[:, 0]
        walking = self.kind == HEADING
        turning = self.kind == TURN
        self.commanded_distance += walking * self.vel_command_b[:, 0] * dt
        self.walked_distance += walking * vx * dt
        # Square distance, as the terrains are square rings around the spawn point.
        offset = self.robot.data.root_pos_w[:, :2] - self._env.scene.env_origins[:, :2]
        self.farthest = torch.maximum(self.farthest, offset.abs().amax(dim=1))
        yaw_command = self.vel_command_b[:, 2]
        self._elapsed += dt
        self._asked += (walking * self.vel_command_b[:, 0] + turning * yaw_command.abs()) * dt
        self._done += (walking * vx + turning * self.robot.data.root_ang_vel_b[:, 2] * yaw_command.sign()) * dt

    def _finish_commands(self, env_ids: torch.Tensor):
        """Add the commands that end now to the statistics of the limit curriculum. Only fast ones count."""
        elapsed = self._elapsed[env_ids]
        for i, (kind, limit) in enumerate(((HEADING, self.vx_limit), (TURN, self.yaw_limit))):
            fast = (self._asked[env_ids] >= 0.7 * limit * elapsed) & (elapsed > 1.0)
            ids = env_ids[(self.kind[env_ids] == kind) & fast & self.counts_for_limits[env_ids]]
            self.achieved[i] += (self._done[ids] / self._asked[ids]).clamp(0.0, 1.0).sum()
            self.finished[i] += len(ids)
        self._asked[env_ids] = 0.0
        self._done[env_ids] = 0.0
        self._elapsed[env_ids] = 0.0

    def _resample_command(self, env_ids: Sequence[int]):
        if isinstance(env_ids, slice):
            env_ids = torch.arange(self.num_envs, device=self.device)[env_ids]
        self._finish_commands(env_ids)
        n, low = len(env_ids), self.cfg.min_speed

        def uniform(lower: float, upper: float) -> torch.Tensor:
            return torch.empty(n, device=self.device).uniform_(lower, upper)

        kind = torch.multinomial(self._shares, n, replacement=True)
        sign = torch.where(uniform(0.0, 1.0) < 0.5, -1.0, 1.0)
        command = torch.zeros(n, 3, device=self.device)
        turn, heading, arc, omni = (kind == k for k in (TURN, HEADING, ARC, OMNI))
        command[:, 2] = torch.where(turn, sign * uniform(low, self.yaw_limit), command[:, 2])
        command[:, 0] = torch.where(heading, uniform(low, self.vx_limit), command[:, 0])
        command[:, 0] = torch.where(arc, uniform(low, self.cfg.arc_vx), command[:, 0])
        command[:, 2] = torch.where(arc, sign * uniform(low, self.cfg.arc_yaw), command[:, 2])
        side = torch.stack([uniform(*r) for r in (self.cfg.omni_vx, self.cfg.omni_vy, self.cfg.omni_yaw)], dim=1)
        # Too slow to be a walking command: use the smallest one.
        slow = torch.linalg.vector_norm(side[:, :2], dim=1) < low
        side[:, 0] = torch.where(slow, low, side[:, 0])
        command = torch.where(omni.unsqueeze(1), side, command)

        self.kind[env_ids] = kind
        self.vel_command_b[env_ids] = command
        self.heading_target[env_ids] = uniform(-torch.pi, torch.pi)
        self.is_heading_env[env_ids] = heading
        self.is_standing_env[env_ids] = kind == STAND

    def _update_command(self):
        error = math_utils.wrap_to_pi(self.heading_target - self.robot.data.heading_w)
        steering = (self.cfg.heading_control_stiffness * error).clamp(-self.yaw_limit, self.yaw_limit)
        self.vel_command_b[:, 2] = torch.where(self.is_heading_env, steering, self.vel_command_b[:, 2])


@configclass
class MixedVelocityCommandCfg(UniformVelocityCommandCfg):
    class_type: type = MixedVelocityCommand

    stand: float = 0.10
    turn: float = 0.20
    heading: float = 0.30
    arc: float = 0.10
    omni: float = 0.30
    """Shares of the five kinds of commands."""

    min_speed: float = 0.1
    """Slowest walking speed [m/s] and turning rate [rad/s]. Anything below is a standing command."""

    start_vx_limit: float = 1.0
    max_vx_limit: float = 1.5
    start_yaw_limit: float = 1.0
    max_yaw_limit: float = 2.0
    """Limits of the heading and turn commands at the start and at the end of the curriculum."""

    arc_vx: float = 1.0
    arc_yaw: float = 1.0
    omni_vx: tuple[float, float] = (-0.6, 1.0)
    omni_vy: tuple[float, float] = (-0.5, 0.5)
    omni_yaw: tuple[float, float] = (-0.5, 0.5)

    limit_ranges: UniformVelocityCommandCfg.Ranges = MISSING
    """Joystick range of the deployed controller, written to deploy.yaml."""
