"""Find out why robots fall on terrain with holes in the training environment.

    python scripts/himloco_rsl_rl/diagnose_falls.py --checkpoint <run>/model_*.pt --headless

Walks a perceptive policy with the settings of the training and prints how often the robots on gaps, beams and stones fall,
split by everything that could be the reason. Action noise, pushes, the external force and the errors of the map are each
switched off for one half of the robots. Nothing is trained.
"""

import argparse
import sys

from isaaclab.app import AppLauncher

import cli_args  # isort: skip

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("--task", type=str, default="Unitree-Go2-Perceptive", help="Name of the task.")
parser.add_argument("--agent", type=str, default="himloco_rsl_rl_cfg", help="Name of the agent configuration.")
parser.add_argument("--num_envs", type=int, default=2048, help="Number of robots.")
parser.add_argument("--seconds", type=float, default=40.0, help="Simulated time.")
parser.add_argument("--seed", type=int, default=None, help="Seed of the environment.")
cli_args.add_himloco_rsl_rl_args(parser)
AppLauncher.add_app_launcher_args(parser)
args_cli, hydra_args = parser.parse_known_args()
sys.argv = [sys.argv[0]] + hydra_args
simulation_app = AppLauncher(args_cli).app

import gymnasium as gym  # noqa: E402
import json  # noqa: E402
import os  # noqa: E402
import torch  # noqa: E402

from isaaclab.managers import SceneEntityCfg  # noqa: E402
from isaaclab_tasks.utils.hydra import hydra_task_config  # noqa: E402

import himloco_lab.tasks  # noqa: E402, F401
from himloco_lab.rsl_rl import HIMOnPolicyRunner, HimlocoVecEnvWrapper  # noqa: E402
from himloco_lab.sensors import FOOT_NAMES  # noqa: E402
from himloco_lab.utils import fall_diagnosis as diagnosis  # noqa: E402


@hydra_task_config(args_cli.task, args_cli.agent)
def main(env_cfg, agent_cfg):
    if not args_cli.checkpoint or not os.path.isfile(args_cli.checkpoint):
        raise ValueError(f"Give --checkpoint <model_*.pt>, not {args_cli.checkpoint}.")
    agent_cfg = cli_args.update_himloco_rsl_rl_cfg(agent_cfg, args_cli)
    env_cfg.scene.num_envs = args_cli.num_envs
    env_cfg.seed = agent_cfg.seed
    env_cfg.sim.device = args_cli.device if args_cli.device is not None else env_cfg.sim.device
    events = env_cfg.events
    events.push_robot.func = diagnosis.only_for(events.push_robot.func, "pushes")
    events.external_force.func = diagnosis.only_for(events.external_force.func, "external force")

    env = HimlocoVecEnvWrapper(
        gym.make(args_cli.task, cfg=env_cfg),
        history_length=agent_cfg.history_length,
        privileged_history_length=agent_cfg.privileged_history_length,
    )
    runner = HIMOnPolicyRunner(env, agent_cfg.to_dict(), log_dir=None, device=agent_cfg.device)
    runner.load(args_cli.checkpoint)
    net, view, base = runner.alg.actor_critic.eval(), runner.alg.view, env.unwrapped
    diagnosis.exact_maps_without_factor(view, base)
    feet = SceneEntityCfg("robot", body_names=FOOT_NAMES, preserve_order=True)
    feet.resolve(base.scene)
    record = diagnosis.FallDiagnosis(base, view, net.encoder, agent_cfg.algorithm.map_terrains, feet.body_ids)
    noisy = diagnosis.has_factor(base, "action noise").unsqueeze(1)

    obs = env.get_observations()
    steps = round(args_cli.seconds / base.step_dt)
    for step in range(steps):
        with torch.inference_mode():
            seen = view.observe(obs[:, :45])
            mean = net.act_inference(obs, seen)
            record.before(seen, net.landing[0])
            obs = env.step(torch.where(noisy, mean + net.std * torch.randn_like(mean), mean))[0]
            manager = base.termination_manager
            record.after({k: manager.get_term(k) for k in manager.active_terms if not manager.get_term_cfg(k).time_out})
        if (step + 1) % 250 == 0:
            print(f"[INFO] {(step + 1) * base.step_dt:.0f} of {args_cli.seconds:.0f} s, {len(record.events)} falls", flush=True)

    text = record.report()
    folder = os.path.dirname(os.path.abspath(args_cli.checkpoint))
    with open(os.path.join(folder, "falls.txt"), "w") as file:
        file.write(text + "\n")
    with open(os.path.join(folder, "falls.json"), "w") as file:
        exposure = [[*key, value] for key, value in record.exposure.items()]
        json.dump({"checkpoint": args_cli.checkpoint, "exposure": exposure, "falls": record.events}, file)
    print("\n" + "=" * 30 + " copy from here\n" + text + "\n" + "=" * 30 + f"\nSaved falls.txt and falls.json in {folder}", flush=True)
    env.close()


if __name__ == "__main__":
    main()
    simulation_app.close()
