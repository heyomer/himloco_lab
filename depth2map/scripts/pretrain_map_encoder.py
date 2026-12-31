"""Train the map encoder of p01 and its footholds on walks of the blind policy. There is no reward and no camera.

In Isaac Lab:

    python scripts/pretrain_map_encoder.py --policy <v2 run>/model_10999.pt --headless

Without Isaac Lab, on walks of scripts/record_walks.py:

    python scripts/pretrain_map_encoder.py --policy <v2 run>/exported/policy.pt --walks walks.npz --test test.npz --device cpu
"""

import argparse
import sys
import time
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("--policy", type=Path, required=True, help="model_*.pt of the blind policy, or policy.pt with --walks")
parser.add_argument("--walks", type=Path, help="recorded walks, instead of Isaac Lab")
parser.add_argument("--test", type=Path, help="other recorded walks for the evaluation")
parser.add_argument("--task", default="Unitree-Go2-Velocity")
parser.add_argument("--num_envs", type=int, default=2048)
parser.add_argument("--iterations", type=int, default=600, help="of 100 policy steps each, so 2 s of walking")
parser.add_argument("--minibatches", type=int, default=16, help="more need less GPU memory")
parser.add_argument("--learning_rate", type=float, default=1e-3)
parser.add_argument("--eval_every", type=int, default=50)
parser.add_argument("--run_name", default="map_encoder")
parser.add_argument("--logs", type=Path, default=Path("logs"))
parser.add_argument("--seed", type=int, default=1)

if any(a.split("=")[0] == "--walks" for a in sys.argv[1:]):
    parser.add_argument("--device", default="cuda:0")
    args, app = parser.parse_args(), None
else:
    from isaaclab.app import AppLauncher

    AppLauncher.add_app_launcher_args(parser)
    args = parser.parse_args()
    app = AppLauncher(args).app

import torch  # noqa: E402

from depth2map.footholds import load_estimator  # noqa: E402
from depth2map.fusion_training import RecordedWalks  # noqa: E402
from depth2map.pretraining import MapPretrainer, report  # noqa: E402


def main():
    torch.manual_seed(args.seed)
    test = None
    if args.walks:
        source = RecordedWalks(args.walks, args.device)
        test = RecordedWalks(args.test, args.device) if args.test else None
    else:
        from depth2map.isaac_robots import IsaacRobots  # needs the running app

        source = IsaacRobots(args.task, args.policy, args.num_envs, args.device, args.seed)
    estimator = load_estimator(args.policy, args.device)
    trainer = MapPretrainer(source, estimator, learning_rate=args.learning_rate, iterations=args.iterations)
    if test:
        rollouts = [MapPretrainer(test, estimator).rollout() for _ in range(5)]
        fixed = {k: torch.cat([r[k] for r in rollouts]) for k in rollouts[0]}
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
        batch = trainer.rollout()
        last = i % args.eval_every == 0 or i == args.iterations
        # A rollout is new to the network until it has been trained on it.
        result = trainer.evaluate(fixed if test else batch) if last else None
        losses = trainer.train_step(batch, args.minibatches)
        if writer:
            for k, v in losses.items():
                writer.add_scalar("Loss/" + k, v, i)
        if last:
            left = (time.time() - begin) / i * (args.iterations - i) / 60
            print(f"iteration {i}  " + "  ".join(f"{k} {v:.4f}" for k, v in losses.items()) + f"  | {left:.1f} min left")
            print(report(result), flush=True)
            if writer:
                for k, v in result.items():
                    writer.add_scalar("Test_" + k.replace(" ", "_").replace("%", "percent"), v, i)
            trainer.save(log / "model.pt", i)
    print(f"Saved {log / 'model.pt'}", flush=True)
    return source


if __name__ == "__main__":
    robots = main()
    if app:
        robots.close()
        app.close()
