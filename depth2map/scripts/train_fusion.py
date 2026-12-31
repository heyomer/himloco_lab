"""Train m02: two terrain estimators, one for the camera and one for the legs, and a network that selects between them.

In Isaac Lab, with the robots of the h01 task and a finished blind policy. The policy walks but does not learn:

    python scripts/train_fusion.py --map logs/<m01 run>/model.pt --policy <v2 run>/model_10999.pt --headless

Without Isaac Lab, on walks of scripts/record_walks.py:

    python scripts/train_fusion.py --map logs/<m01 run>/model.pt --walks walks.npz --test test.npz --device cpu
"""

import argparse
import sys
import time
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("--map", type=Path, required=True, help="model.pt of m01")
parser.add_argument("--policy", type=Path, help="model_*.pt of the blind policy")
parser.add_argument("--walks", type=Path, help="recorded walks, instead of Isaac Lab")
parser.add_argument("--test", type=Path, help="other recorded walks for the evaluation")
parser.add_argument("--task", default="Unitree-Go2-Velocity")
parser.add_argument("--num_envs", type=int, default=1024)
parser.add_argument("--iterations", type=int, default=3000, help="of 50 policy steps each, so 1 s of walking")
parser.add_argument("--minibatches", type=int, default=4, help="more need less GPU memory")
parser.add_argument("--learning_rate", type=float, default=1e-3)
parser.add_argument("--eval_every", type=int, default=100)
parser.add_argument("--run_name", default="m02")
parser.add_argument("--logs", type=Path, default=Path("logs"))
parser.add_argument("--seed", type=int, default=1)

if any(a.split("=")[0] == "--walks" for a in sys.argv[1:]):
    parser.add_argument("--device", default="cuda:0")
    args, app = parser.parse_args(), None
else:
    from isaaclab.app import AppLauncher

    AppLauncher.add_app_launcher_args(parser)
    args = parser.parse_args()
    if args.policy is None:
        parser.error("Isaac Lab needs --policy.")
    app = AppLauncher(args).app

import torch  # noqa: E402

from depth2map.fusion_training import FusionTrainer, RecordedWalks, table  # noqa: E402
from depth2map.mapper import load_checkpoint  # noqa: E402


class IsaacRobots:
    """The robots of the h01 task, driven by the blind policy."""

    def __init__(self):
        import gymnasium as gym
        import himloco_lab.tasks  # noqa: F401
        from himloco_lab.rsl_rl import HIMOnPolicyRunner, HimlocoVecEnvWrapper
        from isaaclab_tasks.utils.parse_cfg import load_cfg_from_registry

        from depth2map.raycast import Mesh
        from depth2map.robot import roll_pitch_yaw

        self._angles = roll_pitch_yaw
        env_cfg = load_cfg_from_registry(args.task, "env_cfg_entry_point")
        agent_cfg = load_cfg_from_registry(args.task, "himloco_rsl_rl_cfg")
        env_cfg.scene.num_envs, env_cfg.seed, env_cfg.sim.device = args.num_envs, args.seed, args.device
        env_cfg.scene.terrain.max_init_terrain_level = None  # any level from the start
        env = gym.make(args.task, cfg=env_cfg)
        self.env = HimlocoVecEnvWrapper(
            env, history_length=agent_cfg.history_length, privileged_history_length=agent_cfg.privileged_history_length
        )
        agent_cfg.device = args.device
        runner = HIMOnPolicyRunner(self.env, agent_cfg.to_dict(), log_dir=None, device=args.device)
        runner.load(str(args.policy.resolve()))
        self.policy = runner.get_inference_policy(device=args.device)
        self.num_envs, self.device = self.env.num_envs, args.device
        self.robot = self.env.unwrapped.scene["robot"]
        # The mesh that the foot sensor has read from the stage.
        self.mesh = Mesh.wrap(self.env.unwrapped.scene.sensors["contact_forces"]._ground, self.device)
        # One step fills the observations after the first reset.
        self.obs = self.env.step(torch.zeros(self.num_envs, self.env.num_actions, device=self.device))[0]
        # Robots that start together would also be reset together.
        self.env.episode_length_buf = torch.randint_like(self.env.episode_length_buf, int(self.env.max_episode_length))
        self.fresh = torch.ones(self.num_envs, dtype=torch.bool, device=self.device)

    @torch.no_grad()
    def step(self):
        obs, critic, _, dones, *_ = self.env.step(self.policy(self.obs))
        self.obs = obs
        started, self.fresh = self.fresh | dones.bool(), torch.zeros_like(self.fresh)
        pose = self.robot.data.root_link_pose_w
        roll, pitch, yaw = self._angles(pose[:, 3:7])
        # The newest observation comes first. In the critic observations the state follows the policy terms.
        return {
            "obs": obs[:, :45].clone(), "state": critic[:, 45:60].clone(), "position": pose[:, :3].clone(),
            "roll": roll, "pitch": pitch, "yaw": yaw, "started": started,
        }  # fmt: skip


def main():
    torch.manual_seed(args.seed)
    map_net, cfg = load_checkpoint(args.map, args.device)
    if args.walks:
        source = RecordedWalks(args.walks, args.device, max(1, args.num_envs // len_walks(args.walks)))
        test = RecordedWalks(args.test, args.device) if args.test else None
    else:
        source, test = IsaacRobots(), None
    trainer = FusionTrainer(source, map_net, cfg, learning_rate=args.learning_rate, iterations=args.iterations)
    log = args.logs / f"{datetime.now():%Y-%m-%d_%H-%M-%S}_{args.run_name}"
    log.mkdir(parents=True)
    try:
        from torch.utils.tensorboard import SummaryWriter

        writer = SummaryWriter(str(log))
    except ImportError:
        writer = None
    count = sum(p.numel() for p in trainer.net.parameters())
    print(f"{count:,} parameters, {source.num_envs} robots, {args.iterations} iterations, logs in {log}", flush=True)
    begin = time.time()
    for i in range(1, args.iterations + 1):
        losses = trainer.train_step(minibatches=args.minibatches)
        if writer:
            for k, v in losses.items():
                writer.add_scalar("Loss/" + k.replace(" ", "_"), v, i)
        if i % args.eval_every == 0 or i == args.iterations:
            if test:
                old = trainer.use(test)
                torch.manual_seed(10_000)
            result = trainer.evaluate(chunks=20 if test else 6)
            if test:
                trainer.restore(old)
                torch.manual_seed(args.seed + i)
            left = (time.time() - begin) / i * (args.iterations - i) / 60
            print(f"iteration {i}  " + "  ".join(f"{k} {v:+.4f}" for k, v in losses.items()) + f"  | {left:.1f} min left")
            print(table(result), flush=True)
            if writer:
                for k, v in result.items():
                    writer.add_scalar("Test_" + k.replace(" ", "_"), v, i)
            trainer.save(log / "model.pt", i)
    print(f"Saved {log / 'model.pt'}")


def len_walks(path) -> int:
    import numpy as np

    with np.load(path) as file:
        return len(file["started"])


if __name__ == "__main__":
    main()
    if app:
        app.close()
