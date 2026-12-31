"""The robots of the h01 task as a source of walks. Import it only after the Isaac Sim app has started."""

from pathlib import Path

import torch

from .raycast import Mesh
from .robot import roll_pitch_yaw


class IsaacRobots:
    """The robots of the h01 task, driven by the blind policy."""

    def __init__(self, task: str, policy, num_envs: int, device: str, seed: int):
        import gymnasium as gym
        import himloco_lab.tasks  # noqa: F401
        from himloco_lab.rsl_rl import HIMOnPolicyRunner, HimlocoVecEnvWrapper
        from isaaclab_tasks.utils.parse_cfg import load_cfg_from_registry

        env_cfg = load_cfg_from_registry(task, "env_cfg_entry_point")
        agent_cfg = load_cfg_from_registry(task, "himloco_rsl_rl_cfg")
        env_cfg.scene.num_envs, env_cfg.seed, env_cfg.sim.device = num_envs, seed, device
        env_cfg.scene.terrain.max_init_terrain_level = None  # any level from the start
        env = gym.make(task, cfg=env_cfg)
        self.env = HimlocoVecEnvWrapper(
            env, history_length=agent_cfg.history_length, privileged_history_length=agent_cfg.privileged_history_length
        )
        agent_cfg.device = device
        runner = HIMOnPolicyRunner(self.env, agent_cfg.to_dict(), log_dir=None, device=device)
        runner.load(str(Path(policy).resolve()))
        self.policy = runner.get_inference_policy(device=device)
        self.num_envs, self.device = self.env.num_envs, device
        self.robot = self.env.unwrapped.scene["robot"]
        # The mesh that the foot sensor has read from the stage.
        self.mesh = Mesh.wrap(self.env.unwrapped.scene.sensors["contact_forces"]._ground, self.device)
        # One step fills the observations after the first reset.
        self.obs = self.env.step(torch.zeros(self.num_envs, self.env.num_actions, device=self.device))[0]
        # Robots that start together would also be reset together.
        self.env.episode_length_buf = torch.randint_like(self.env.episode_length_buf, int(self.env.max_episode_length))
        self.fresh = torch.ones(self.num_envs, dtype=torch.bool, device=self.device)

    def close(self):
        """Close the simulation. Without this, the app hangs when it is closed."""
        self.env.close()

    @torch.no_grad()
    def step(self):
        obs, critic, _, dones, *_ = self.env.step(self.policy(self.obs))
        self.obs = obs
        started, self.fresh = self.fresh | dones.bool(), torch.zeros_like(self.fresh)
        pose = self.robot.data.root_link_pose_w
        roll, pitch, yaw = roll_pitch_yaw(pose[:, 3:7])
        # The newest observation comes first. In the critic observations the state follows the policy terms.
        return {
            "obs": obs[:, :45].clone(), "state": critic[:, 45:60].clone(), "position": pose[:, :3].clone(),
            "roll": roll, "pitch": pitch, "yaw": yaw, "started": started,
        }  # fmt: skip
