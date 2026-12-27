from __future__ import annotations

import numpy as np
import torch
from collections.abc import Sequence
from typing import TYPE_CHECKING

from isaaclab.managers import CurriculumTermCfg, ManagerTermBase

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv


def lin_vel_cmd_levels(
    env: ManagerBasedRLEnv,
    env_ids: Sequence[int],
    reward_term_name: str = "track_lin_vel_xy",
) -> torch.Tensor:
    command_term = env.command_manager.get_term("base_velocity")
    ranges = command_term.cfg.ranges
    limit_ranges = command_term.cfg.curriculums_limit_ranges
    
    # Split environments into low-vel and high-vel groups
    low_vel_env_ids = (env_ids >= (env.num_envs * command_term.cfg.rel_high_vel_envs))
    high_vel_env_ids = (env_ids < (env.num_envs * command_term.cfg.rel_high_vel_envs))
    low_vel_env_ids = env_ids[low_vel_env_ids.nonzero(as_tuple=True)]
    high_vel_env_ids = env_ids[high_vel_env_ids.nonzero(as_tuple=True)]

    reward_term = env.reward_manager.get_term_cfg(reward_term_name)
    
    if env.common_step_counter % env.max_episode_length == 0:
        # Calculate rewards separately for low and high vel groups
        reward_low = torch.mean(env.reward_manager._episode_sums[reward_term_name][low_vel_env_ids]) / env.max_episode_length_s if len(low_vel_env_ids) > 0 else 0.0
        reward_high = torch.mean(env.reward_manager._episode_sums[reward_term_name][high_vel_env_ids]) / env.max_episode_length_s if len(high_vel_env_ids) > 0 else 0.0
        
        # Only update curriculum if both groups are performing well
        if reward_low > reward_term.weight * 0.8 and reward_high > reward_term.weight * 0.8:
            delta_command = torch.tensor([-0.2, 0.2], device=env.device)
            ranges.lin_vel_x = torch.clamp(
                torch.tensor(ranges.lin_vel_x, device=env.device) + delta_command,
                limit_ranges[0],
                limit_ranges[1],
            ).tolist()

    return torch.tensor(ranges.lin_vel_x[1], device=env.device)


def _terrain_column_names(env: ManagerBasedRLEnv) -> list[str] | None:
    """Sub-terrain name of each terrain column, with the rule of TerrainGenerator._generate_curriculum_terrains."""
    generator = env.scene.terrain.cfg.terrain_generator
    if env.scene.terrain.cfg.terrain_type != "generator" or generator is None:
        return None
    names = list(generator.sub_terrains)
    shares = np.array([cfg.proportion for cfg in generator.sub_terrains.values()])
    edges = np.cumsum(shares / shares.sum())
    return [names[np.min(np.where(i / generator.num_cols + 0.001 < edges)[0])] for i in range(generator.num_cols)]


class terrain_levels_walk(ManagerTermBase):
    """Terrain levels from how far each robot walked with its heading commands.

    Commands change several times per episode, so the distance to the spawn point alone says little: a robot that was
    asked to stand, turn or walk in circles would be sent to easier terrain. A robot moves up if it left the spawn
    platform by a clear margin and covered most of the commanded distance, and down if it covered less than half of it
    or fell. Returns the mean level, also for each terrain type.
    """

    def __init__(self, cfg: CurriculumTermCfg, env: ManagerBasedRLEnv):
        super().__init__(cfg, env)
        self._columns = _terrain_column_names(env)

    def __call__(
        self,
        env: ManagerBasedRLEnv,
        env_ids: Sequence[int],
        command_name: str,
        min_distance: float,
        up_share: float,
        down_share: float,
    ) -> dict[str, torch.Tensor]:
        terrain = env.scene.terrain
        command = env.command_manager.get_term(command_name)
        commanded = command.commanded_distance[env_ids]
        share = command.walked_distance[env_ids] / commanded.clamp_min(1.0e-3)
        fell = env.termination_manager.terminated[env_ids]
        # Less than one commanded meter is too little to judge a robot.
        enough = commanded > 1.0
        move_up = enough & (share > up_share) & (command.farthest[env_ids] > min_distance) & ~fell
        move_down = (enough & (share < down_share)) | fell
        terrain.update_env_origins(env_ids, move_up, move_down & ~move_up)

        levels = terrain.terrain_levels.float()
        state = {"mean": levels.mean()}
        if self._columns is not None:
            for name in dict.fromkeys(self._columns):
                columns = [i for i, column in enumerate(self._columns) if column == name]
                on_type = (terrain.terrain_types >= columns[0]) & (terrain.terrain_types <= columns[-1])
                if on_type.any():
                    state[name] = levels[on_type].mean()
        return state


class command_limits(ManagerTermBase):
    """Raise the vx and yaw limits of MixedVelocityCommand, each on its own, once the robots keep up with them.

    A limit rises when the fast commands (70% of the limit or more) of the last ``interval`` steps were followed to at
    least ``share`` on average. Only robots on the terrains in ``terrain_names`` count, as nobody has to keep up on
    the hardest stairs.
    """

    def __init__(self, cfg: CurriculumTermCfg, env: ManagerBasedRLEnv):
        super().__init__(cfg, env)
        self._last_update = 0
        columns = _terrain_column_names(env)
        if columns is not None:
            term = env.command_manager.get_term(cfg.params["command_name"])
            easy = torch.tensor([name in cfg.params["terrain_names"] for name in columns], device=env.device)
            if not easy.any():
                raise ValueError(f"None of {cfg.params['terrain_names']} is in the terrain.")
            term.counts_for_limits = easy[env.scene.terrain.terrain_types]

    def __call__(
        self,
        env: ManagerBasedRLEnv,
        env_ids: Sequence[int],
        command_name: str,
        terrain_names: list[str],
        share: float,
        vx_step: float,
        yaw_step: float,
        interval: int,
        min_commands: int = 50,
    ) -> dict[str, float]:
        term = env.command_manager.get_term(command_name)
        if env.common_step_counter - self._last_update >= interval:
            self._last_update = env.common_step_counter
            good = (term.finished >= min_commands) & (term.achieved >= share * term.finished)
            if good[0]:
                term.vx_limit = min(term.vx_limit + vx_step, term.cfg.max_vx_limit)
            if good[1]:
                term.yaw_limit = min(term.yaw_limit + yaw_step, term.cfg.max_yaw_limit)
            term.achieved.zero_()
            term.finished.zero_()
        return {"vx": term.vx_limit, "yaw": term.yaw_limit}


def tracking_tolerance(
    env: ManagerBasedRLEnv,
    env_ids: Sequence[int],
    std_terms: list[str],
    tolerance_terms: list[str],
    start: float,
    end: float,
    start_step: int,
    end_step: int,
) -> float:
    """Tighten the velocity tolerance in exp(-error^2 / tolerance) linearly from start to end.

    Steps are environment steps, so iterations times num_steps_per_env. ``std_terms`` are the tracking rewards of
    Isaac Lab, which take the square root, and ``tolerance_terms`` the rewards that are multiplied by tracking.
    """
    progress = min(max((env.common_step_counter - start_step) / (end_step - start_step), 0.0), 1.0)
    tolerance = start + progress * (end - start)
    for name in std_terms:
        env.reward_manager.get_term_cfg(name).params["std"] = tolerance**0.5
    for name in tolerance_terms:
        env.reward_manager.get_term_cfg(name).params["tolerance"] = tolerance
    return tolerance
