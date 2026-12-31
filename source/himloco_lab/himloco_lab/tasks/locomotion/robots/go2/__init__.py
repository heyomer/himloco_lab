import gymnasium as gym

gym.register(
    id="Unitree-Go2-Velocity",
    entry_point="himloco_lab.envs:HimlocoManagerBasedRLEnv",
    # entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.velocity_env_cfg:RobotEnvCfg",
        "himloco_rsl_rl_cfg": f"himloco_lab.tasks.locomotion.agents.himloco_rsl_rl_cfg:PPORunnerCfg",
        "rsl_rl_cfg_entry_point": f"himloco_lab.tasks.locomotion.agents.rsl_rl_ppo_cfg:BasePPORunnerCfg"
    },
)

gym.register(
    id="Unitree-Go2-Velocity-Play",
    entry_point="himloco_lab.envs:HimlocoManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.velocity_env_cfg:RobotPlayEnvCfg",
        "himloco_rsl_rl_cfg": f"himloco_lab.tasks.locomotion.agents.himloco_rsl_rl_cfg:PPORunnerCfg",
    },
)

for _name, _cfg in (("Unitree-Go2-Perceptive", "PerceptiveEnvCfg"), ("Unitree-Go2-Perceptive-Play", "PerceptivePlayEnvCfg")):
    gym.register(
        id=_name,
        entry_point="himloco_lab.envs:HimlocoManagerBasedRLEnv",
        disable_env_checker=True,
        kwargs={
            "env_cfg_entry_point": f"{__name__}.perceptive_env_cfg:{_cfg}",
            "play_env_cfg_entry_point": f"{__name__}.perceptive_env_cfg:{_cfg}",
            "himloco_rsl_rl_cfg": "himloco_lab.tasks.locomotion.agents.perceptive_cfg:PerceptiveRunnerCfg",
        },
    )
