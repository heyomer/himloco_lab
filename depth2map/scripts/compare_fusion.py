"""Compare ways to build the map on walks over every kind of random terrain.

    python scripts/compare_fusion.py logs/<run>/model.pt [--ame2 <clone of leggedrobotics/ame2_minimal>]

All maps get the same images and the same network. With --ame2 the two maps of ame2_minimal run as well. Their code is
loaded from your clone and is not part of this repository (GPL-3.0). Errors are in cm, at the 17x11 points of the policy.
"""

import argparse
import sys
from dataclasses import replace
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from depth2map.geometry import cell_centres, depth_to_points, points_to_grid  # noqa: E402
from depth2map.mapper import Mapper, load_checkpoint  # noqa: E402
from depth2map.metrics import near_edge  # noqa: E402
from depth2map.noise import camera_noise  # noqa: E402
from depth2map.scene import Scene  # noqa: E402
from depth2map.terrain import TYPES  # noqa: E402


def walk(scene: Scene, robots: int, steps: int):
    """Depth images, measured and true poses of robots that walk 5 cm between two images."""
    noise, camera, device = scene.cfg.noise, scene.cfg.camera, scene.device

    def u(scale, *shape):
        return (2.0 * torch.rand(robots, *shape, device=device) - 1.0) * scale

    start = scene.centres[torch.randint(len(scene.centres), (robots,), device=device)] * 0.5
    xy, yaw = start + u(1.0, 2), u(torch.pi)
    shift, tilt, turn, height = u(noise.mount_shift, 3), u(noise.mount_tilt, 3), u(0.02), None
    for _ in range(steps):
        ground, roll, pitch = scene.support(xy, yaw)
        height = ground if height is None else height + 0.4 * (ground - height)
        roll, pitch = (0.6 * roll).clamp(-0.5, 0.5) + u(0.03), (0.7 * pitch).clamp(-0.6, 0.6) + u(0.05)
        position = torch.cat((xy, (height + 0.32).unsqueeze(1)), dim=1)
        depth = camera_noise(scene.render(position, roll, pitch, yaw, shift, tilt), camera, noise)
        yield depth, position, roll + u(noise.imu_tilt), pitch + u(noise.imu_tilt), yaw
        yaw = yaw + turn
        xy = xy + 0.05 * torch.stack((yaw.cos(), yaw.sin()), dim=1)


class Ame2Map:
    """The paper map or the newer lidar map of ame2_minimal behind the calls of ``Mapper``."""

    def __init__(self, code, net, cfg, robots: int, device: str, lidar: bool, soft: bool):
        self.net, self.cfg, self.robots, self.device, self.lidar, self.soft = net, cfg, robots, device, lidar, soft
        cells, f = cell_centres(cfg.grid, device), cfg.fusion
        size = {"batch_size": robots, "res": f.resolution, "size_m": 6.0, "device": torch.device(device)}
        if lidar:
            self.map = code.LivoxGlobalProbWinnerPipeline(cells[..., 0], cells[..., 1], init_var=10.0, tau_min=0.5, **size)
        else:
            self.map = code.BatchedGlobalProbWinnerPipeline(
                cells[..., 0], cells[..., 1], init_var=f.start_variance, h_bias=f.start_height, **size
            )
        self.rays, self.started = Mapper(None, cfg, 1, device).rays, False

    @torch.no_grad()
    def update(self, depth, position, roll, pitch, yaw):
        x, y, z = position.unbind(1)
        observed = points_to_grid(*depth_to_points(depth, self.rays, roll, pitch, self.cfg.camera), self.cfg.grid)
        height, log_variance = self.net(observed)
        if self.lidar:
            # Its sign for a hole.
            height = torch.where(height < self.cfg.grid.empty + 0.05, -3.0, height)
        if not self.started:
            self.map.seed_episode(torch.arange(self.robots, device=self.device), x, y, z, yaw)
            self.started = True
        self.map.set_pose(x, y, z, yaw)
        still = torch.zeros_like(x)
        self.map.step(still, still, still, still, height, log_variance)

    def query(self, position, yaw, points):
        self.map.set_pose(*position.unbind(1), yaw)
        export = self.map.export_to_base_soft if self.soft else self.map.export_to_base
        height, variance = export(points[None, :, 0], points[None, :, 1])
        return height.flatten(1), variance.flatten(1)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("model", type=Path)
    parser.add_argument("--ame2", type=Path)
    parser.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--robots", type=int, default=32)
    parser.add_argument("--steps", type=int, default=60)
    args = parser.parse_args()
    device, n = args.device, args.robots
    net, cfg = load_checkpoint(args.model, device)
    plain = replace(cfg, fusion=replace(cfg.fusion, keep_measured=False, smooth_count=0))
    makers = {
        "points only": lambda: Mapper(None, cfg, n, device),
        "rule of AME-2": lambda: Mapper(net, plain, n, device),
        "ours, network": lambda: Mapper(net, cfg, n, device),
        "ours, fill only": lambda: Mapper(net, cfg, n, device, fill_only=True),
    }
    if args.ame2:
        sys.path.insert(0, str(args.ame2 / "ame2/ame2/sensors"))
        import neural_mapping_utils as code

        for lidar in (False, True):
            for soft in (False, True):
                name = f"ame2_minimal {'lidar' if lidar else 'paper'}{' soft' if soft else ''}"
                makers[name] = lambda lidar=lidar, soft=soft: Ame2Map(code, net, cfg, n, device, lidar, soft)

    points = Mapper(None, cfg, 1, device).map.query_points
    columns = round(cfg.query.length / cfg.query.resolution) + 1
    errors = {name: {} for name in makers}
    for kind in TYPES:
        torch.manual_seed(5)
        scene = Scene.random(cfg, 5, 777, device, only=kind)
        frames = list(walk(scene, n, args.steps))
        # Judge the last images, when the robot stands on ground that it has seen.
        judged = range(args.steps * 3 // 4, args.steps)
        truth = torch.stack([scene.truth(frames[t][1], frames[t][4], points) for t in judged])
        edge = near_edge(truth.view(-1, truth.shape[-1] // columns, columns)).view_as(truth)
        for name, make in makers.items():
            torch.manual_seed(0)
            mapper, heights = make(), []
            for t, frame in enumerate(frames):
                mapper.update(*frame)
                if t in judged:
                    heights.append(mapper.query(frame[1], frame[4], points)[0])
            error = 100 * (torch.stack(heights).clamp(cfg.grid.empty, cfg.grid.max_height) - truth).abs()
            errors[name][kind] = (error, edge)
        print(f"walked over {kind}", flush=True)

    print(f"\n{'mean error [cm]':26s}" + " ".join(f"{k[:9]:>9s}" for k in TYPES) + " |     all     P95  <3 cm %   flat  edges")
    for name, by_kind in errors.items():
        error, edge = (torch.stack([by_kind[k][i] for k in TYPES]) for i in (0, 1))
        p95 = torch.sort(error.flatten()).values[int(0.95 * error.numel())]
        print(f"{name:26s}" + " ".join(f"{e.mean():9.1f}" for e in error)
              + f" | {error.mean():7.1f} {p95:7.1f} {100 * (error < 3).float().mean():8.1f}"
              f" {error[~edge].mean():6.1f} {error[edge].mean():6.1f}")


if __name__ == "__main__":
    main()
