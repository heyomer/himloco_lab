"""Train m02: two terrain estimators, one for the camera and one for the legs, and a network that selects between them.

In Isaac Lab, with the robots of the h01 task and a finished blind policy. The policy walks but does not learn:

    python scripts/train_fusion.py --map logs/<m01 run>/model.pt --policy <v2 run>/model_10999.pt --headless

On terrain with holes, with a policy that gets the true map, the task is Unitree-Go2-Perceptive:

    python scripts/train_fusion.py --map logs/<m01 run>/model.pt --policy <p04 run>/model_3000.pt --resume logs/<m02 run>/model.pt --headless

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
parser.add_argument("--policy", type=Path, help="model_*.pt of the blind policy or of one with a map")
parser.add_argument("--walks", type=Path, help="recorded walks, instead of Isaac Lab")
parser.add_argument("--resume", type=Path, help="model.pt of an earlier m02 to continue with")
parser.add_argument("--test", type=Path, help="other recorded walks for the evaluation")
parser.add_argument("--task", help="by default the one in which the policy was trained")
parser.add_argument("--num_envs", type=int, default=1024)
parser.add_argument("--vector_memory", action="store_true", help="remember what the camera saw in a vector, as the first m02")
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


def main():
    torch.manual_seed(args.seed)
    map_net, cfg = load_checkpoint(args.map, args.device)
    if args.walks:
        source = RecordedWalks(args.walks, args.device, max(1, args.num_envs // len_walks(args.walks)))
        test = RecordedWalks(args.test, args.device) if args.test else None
    else:
        from depth2map.isaac_robots import IsaacRobots  # needs the running app

        weights = torch.load(args.policy, map_location="cpu", weights_only=True)["model_state_dict"]
        task = args.task or ("Unitree-Go2-Perceptive" if "actor_new.weight" in weights else "Unitree-Go2-Velocity")
        print(f"Robots of {task}", flush=True)
        source, test = IsaacRobots(task, args.policy, args.num_envs, args.device, args.seed), None
    trainer = FusionTrainer(source, map_net, cfg, learning_rate=args.learning_rate, iterations=args.iterations,
                            grid_memory=not args.vector_memory)  # fmt: skip
    if args.resume:
        trainer.load(args.resume)
    log = args.logs / f"{datetime.now():%Y-%m-%d_%H-%M-%S}_{args.run_name}"
    log.mkdir(parents=True)
    try:
        from torch.utils.tensorboard import SummaryWriter

        writer = SummaryWriter(str(log))
    except ImportError:
        writer = None
    count = sum(p.numel() for m in (trainer.net, trainer.sharpener) for p in m.parameters())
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
    print(f"Saved {log / 'model.pt'}", flush=True)
    return source


def len_walks(path) -> int:
    import numpy as np

    with np.load(path) as file:
        return len(file["started"])


if __name__ == "__main__":
    robots = main()
    if app:
        robots.close()
        app.close()
