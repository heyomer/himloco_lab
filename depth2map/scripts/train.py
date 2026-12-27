"""Train the map network on random terrain. Needs PyTorch, Warp and NumPy, no Isaac Sim.

    python scripts/train.py --run_name m01                     # 54 million frames on a GPU, as in AME-2
    python scripts/train.py --device cpu --decimate 2 --frames 200000 --batch 64 --channels 16 32 64 --learning_rate 6e-3   # a quick look
"""

import argparse
import json
import sys
import time
from dataclasses import asdict
from datetime import datetime
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from depth2map.config import CameraCfg, Config  # noqa: E402
from depth2map.metrics import map_errors  # noqa: E402
from depth2map.model import MapNet, map_loss  # noqa: E402
from depth2map.scene import Scene  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run_name", default="m01")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--frames", type=float, default=54e6)
    parser.add_argument("--batch", type=int, default=4096)
    parser.add_argument("--learning_rate", type=float, default=4e-3)
    parser.add_argument("--channels", type=int, nargs=3, default=(24, 48, 96))
    parser.add_argument("--decimate", type=int, default=1, help="use fewer camera pixels, for tests on a CPU")
    parser.add_argument("--rows", type=int, default=16, help="terrain tiles per side")
    parser.add_argument("--renew", type=int, default=250, help="batches between two new terrains")
    parser.add_argument("--epochs_per_batch", type=int, default=1, help="reuse of every batch, for slow rendering")
    parser.add_argument("--logs", type=Path, default=Path("logs"))
    parser.add_argument("--seed", type=int, default=1)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    device = args.device
    cfg = Config(camera=CameraCfg().decimate(args.decimate)) if args.decimate > 1 else Config()
    log = args.logs / f"{datetime.now():%Y-%m-%d_%H-%M-%S}_{args.run_name}"
    log.mkdir(parents=True)
    (log / "config.json").write_text(json.dumps({"args": vars(args) | {"logs": str(args.logs)}, "config": asdict(cfg)}, indent=2))
    try:
        from torch.utils.tensorboard import SummaryWriter

        writer = SummaryWriter(str(log))
    except ImportError:
        writer = None

    net = MapNet(cfg.grid, args.channels).to(device)
    optimizer = torch.optim.AdamW(net.parameters(), lr=args.learning_rate, weight_decay=1e-4)
    batches = max(1, int(args.frames / args.batch))
    steps = batches * args.epochs_per_batch
    warmup = max(0.05, min(0.5, 2 / steps))
    schedule = torch.optim.lr_scheduler.OneCycleLR(optimizer, args.learning_rate, total_steps=steps, pct_start=warmup)
    # The same unseen terrain and images for every evaluation and every run.
    torch.manual_seed(10_000)
    test = Scene.random(cfg, 12, 10_000, device)
    size = min(args.batch, 1024)
    test_set = [test.sample(size) for _ in range(4)]
    torch.manual_seed(args.seed)

    def save(name):
        state = {"model": net.state_dict(), "channels": tuple(args.channels), "config": asdict(cfg), "frames": frames}
        torch.save(state, log / name)

    print(f"{sum(p.numel() for p in net.parameters()):,} parameters, {batches:,} batches of {args.batch}, logs in {log}")
    frames, start, scene, average = 0, time.time(), None, None
    every = max(1, batches // 50)
    for batch in range(1, batches + 1):
        if scene is None or batch % args.renew == 0:
            scene = Scene.random(cfg, args.rows, args.seed * 100_000 + batch, device)
        observed, truth = scene.sample(args.batch)
        for _ in range(args.epochs_per_batch):
            # Mirror half of the samples: twice the terrain for free.
            flip = torch.rand(len(truth), 1, 1, device=device) < 0.5
            x, y = (torch.where(flip, t.flip(2), t) for t in (observed, truth))
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device.startswith("cuda")):
                height, log_variance = net(x)
            loss = map_loss(height.float(), log_variance.float(), y)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            optimizer.step()
            schedule.step()
        frames += args.batch
        average = loss.detach() if average is None else 0.98 * average + 0.02 * loss.detach()
        if batch % every == 0 or batch == batches:
            net.eval()
            with torch.no_grad():
                parts = [map_errors(*net(x), x, y, cfg.grid) for x, y in test_set]
            net.train()
            result = {k: sum(p[k] for p in parts) / len(parts) for k in parts[0]}
            seconds = time.time() - start
            left = seconds / batch * (batches - batch)
            print(f"{frames/1e6:7.2f}M frames  loss {average.item():+.4f}  "
                  + "  ".join(f"{k} {v:.1f}" for k, v in result.items())
                  + f"  | {frames/seconds:,.0f} frames/s, {left/60:.1f} min left", flush=True)
            if writer:
                writer.add_scalar("Loss/train", average.item(), frames)
                for k, v in result.items():
                    writer.add_scalar("Test/" + k.replace(" ", "_"), v, frames)
            save("model.pt")
    print(f"Saved {log / 'model.pt'}")


if __name__ == "__main__":
    main()
