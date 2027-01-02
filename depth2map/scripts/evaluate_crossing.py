"""Count how often a policy crosses gaps, beams and stones in MuJoCo with a map from the simulated depth camera.

    python scripts/evaluate_crossing.py <p03b run>/model_1500.pt --scene <unitree_mujoco>/unitree_robots/go2/scene_perceptive.xml \
        --map true fusion:<m02 run>/model.pt learned:<m02 run>/model.pt learned:<m03 run>/model.pt

Maps:
    true            the real ground, with the deviation that the policy knows from its training
    fusion:PATH     m01 and the rules of AME-2, with the true position of the robot (see --drift)
    learned:PATH    the memory of m02 or m03, which needs no position

Every robot starts in the middle of a tile, heads for one of its four sides and has crossed the terrain 3.7 m away from the
middle. It has fallen with a foot 20 cm below the surface, with its base lower than 17 cm or tilted by more than 60 degrees.
All maps get the same starts. The camera has the noise, the delay and the mounting errors of the training, but no grass,
water or failures. It needs no Isaac Lab.
"""

import argparse
import json
import math
import sys
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import mujoco
import numpy as np
import torch

sys.path[:0] = [str(Path(__file__).resolve().parents[1]), str(Path(__file__).resolve().parent)]
from export_policy import PolicyWithMap  # noqa: E402
from record_walks import DAMPING, JOINTS, LEGS, SCALE, STIFFNESS, TORQUE, ground_mesh  # noqa: E402

from depth2map.config import Config, QueryCfg  # noqa: E402
from depth2map.deception import DeceptionCfg, DeceptiveCamera  # noqa: E402
from depth2map.estimators import MapSharpener, TerrainEstimator, prepare_images, query_points  # noqa: E402
from depth2map.fusion import HeightMap  # noqa: E402
from depth2map.fusion_training import DEEP  # noqa: E402
from depth2map.model import MapNet  # noqa: E402
from depth2map.raycast import Mesh  # noqa: E402
from depth2map.robot import DEFAULT_JOINT_POS, FOOT_RADIUS  # noqa: E402

CLEAR = DeceptionCfg(grass=0.0, water=0.0, fail_rate=0.0, bad_mount=0.0)
STAND = 25
"""Policy steps without a command at the beginning."""
WARM_UP = 50
"""Policy steps until the errors of the map count."""


class TrueMap:
    def __init__(self, path, mesh: Mesh, n: int, device: str, drift: float):
        pass

    def step(self, pose: dict, obs: torch.Tensor, truth: torch.Tensor):
        return truth, torch.full_like(truth, 0.012)


class _CameraMap:
    def __init__(self, path, mesh: Mesh, n: int, device: str, drift: float):
        self.n, self.device, self.cfg, self.drift = n, device, Config(), drift
        self.checkpoint = torch.load(path, map_location=device, weights_only=True)
        self.map_net = MapNet(self.cfg.grid, self.checkpoint["channels"]).to(device).eval()
        self.map_net.load_state_dict(self.checkpoint["map_net"])
        self.camera = DeceptiveCamera(self.cfg, mesh, n, device, CLEAR)
        self.started = torch.ones(n, dtype=torch.bool, device=device)

    def images(self, pose: dict):
        """Robots that get an image in this step, and their local grids."""
        out = self.camera.step(pose["position"], pose["roll"], pose["pitch"], pose["yaw"], self.started)
        self.started = torch.zeros_like(self.started)
        return out


class LearnedMap(_CameraMap):
    def __init__(self, *args):
        super().__init__(*args)
        grid_memory = self.checkpoint.get("grid_memory", False)
        self.net = TerrainEstimator(self.cfg.query, self.cfg.grid, grid_memory=grid_memory).to(self.device).eval()
        self.net.load_state_dict(self.checkpoint["model"])
        self.sharpener = None
        if "sharpener" in self.checkpoint:
            self.sharpener = MapSharpener(self.cfg.query).to(self.device).eval()
            self.sharpener.load_state_dict(self.checkpoint["sharpener"])
        self.memory = self.net.start(self.n, self.device)

    def step(self, pose, obs, truth):
        started = self.started[None]
        ids, grids = self.images(pose)
        images = prepare_images(self.map_net, grids)
        out, self.memory = self.net(
            obs[None], started, images, torch.zeros_like(ids), ids, self.memory, self.camera.delay[ids]
        )
        out = {k: v[0] for k, v in out.items()}
        height, variance = out["height"], out["variance"]
        if self.sharpener:
            height, log_variance = self.sharpener(out)
            variance = log_variance.exp()
        return height.clamp(self.cfg.grid.empty, self.cfg.grid.max_height), variance.sqrt()


class FusedMap(_CameraMap):
    """One ``HeightMap`` for all robots whose images arrive at the same time, as it takes an image of every robot."""

    def __init__(self, *args):
        super().__init__(*args)
        camera = self.camera
        phase = torch.arange(self.n, device=self.device) % camera.d.image_every
        first = phase + camera.delay
        self.groups = [(first == k).nonzero().squeeze(1) for k in first.unique().tolist()]
        self.maps = [HeightMap(self.cfg, len(ids), self.device) for ids in self.groups]
        self.past = deque(maxlen=camera.d.delay[1] + 1)
        self.shift = torch.zeros(self.n, 3, device=self.device)
        self.direction = torch.sign(torch.randn(self.n, 3, device=self.device))
        self.last = None

    def step(self, pose, obs, truth):
        true = pose["position"]
        if self.last is not None:
            self.shift += self.drift * self.direction * (true - self.last)[:, :2].norm(dim=1, keepdim=True)
        self.last = true
        position, yaw = true + self.shift, pose["yaw"]
        self.past.appendleft((position, yaw))
        ids, grids = self.images(pose)
        place = torch.full((self.n,), -1, dtype=torch.long, device=self.device)
        place[ids] = torch.arange(len(ids), device=self.device)
        height, deviation = torch.empty_like(truth), torch.empty_like(truth)
        if len(ids):
            told, log_variance = self.map_net(grids)
            positions, yaws = (torch.stack(v) for v in zip(*self.past))
        for group, memory in zip(self.groups, self.maps):
            rows = place[group]
            if (rows >= 0).all():
                ago = self.camera.delay[group]
                memory.update(told[rows], log_variance[rows].exp(), grids[rows] > self.cfg.grid.empty,
                              positions[ago, group], yaws[ago, group])  # fmt: skip
            elif (rows >= 0).any():
                raise RuntimeError("The images of a group do not arrive together.")
            memory.move(position[group])
            h, variance = memory.query(position[group], yaw[group])
            height[group], deviation[group] = h, variance.sqrt()
        return height.clamp(self.cfg.grid.empty, self.cfg.grid.max_height), deviation


MAPS = {"true": TrueMap, "fusion": FusedMap, "learned": LearnedMap}


class Robots:
    """Robots in one scene that do not meet, as each has a simulation of its own."""

    def __init__(self, model, keys: list[int], seed: int, threads: int):
        self.model, self.n = model, len(keys)
        self.data = [mujoco.MjData(model) for _ in keys]
        self.q = np.array([model.joint(j).qposadr[0] for j in JOINTS])
        self.v = np.array([model.joint(j).dofadr[0] for j in JOINTS])
        motor = {model.actuator_trnid[a, 0]: a for a in range(model.nu)}
        self.motors = np.array([motor[model.joint(j).id] for j in JOINTS])
        self.feet = [model.geom(leg).id for leg in LEGS]
        self.base = model.jnt_bodyid[0]
        self.default = np.array(DEFAULT_JOINT_POS)
        self.substeps = round(0.02 / model.opt.timestep)
        self.pool, self.threads = ThreadPoolExecutor(threads), threads
        rng = np.random.default_rng(seed)
        self.heading = rng.integers(4, size=self.n) * np.pi / 2 + rng.uniform(-0.25, 0.25, self.n)
        self.middle = np.zeros((self.n, 2))
        for i, (data, key) in enumerate(zip(self.data, keys)):
            mujoco.mj_resetDataKeyframe(model, data, key)
            self.middle[i] = data.qpos[:2]
            data.qpos[:2] += rng.uniform(-0.3, 0.3, 2)
            data.qpos[2] = 0.37
            data.qpos[3:7] = np.cos(self.heading[i] / 2), 0.0, 0.0, np.sin(self.heading[i] / 2)
            data.qpos[self.q], data.qvel[:] = self.default, 0.0
            mujoco.mj_forward(model, data)

    def read(self):
        rotation = np.stack([d.xmat[self.base].reshape(3, 3) for d in self.data])
        position = np.stack([d.qpos[:3] for d in self.data])
        lowest = np.stack([d.geom_xpos[self.feet][:, 2].min() for d in self.data]) - FOOT_RADIUS
        return position, rotation, lowest

    def observe(self, rotation, command, action):
        spin = np.stack([d.qvel[3:6] for d in self.data]) * 0.25
        q, dq = np.stack([d.qpos[self.q] for d in self.data]), np.stack([d.qvel[self.v] for d in self.data])
        return np.concatenate((command, spin, -rotation[:, 2], q - self.default, dq * 0.05, action), 1).astype(np.float32)

    def walk(self, ids, action):
        def some(part):
            for i in part:
                data, target = self.data[i], self.default + SCALE * action[i]
                for _ in range(self.substeps):
                    torque = STIFFNESS * (target - data.qpos[self.q]) - DAMPING * data.qvel[self.v]
                    data.ctrl[self.motors] = np.clip(torque, -TORQUE, TORQUE)
                    mujoco.mj_step(self.model, data)

        list(self.pool.map(some, np.array_split(ids, self.threads)))


def interval(successes: int, n: int) -> tuple[float, float]:
    """Where the true share lies with 95 % (Wilson)."""
    z, p = 1.96, successes / n
    middle, half = p + z * z / (2 * n), z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return (middle - half) / (1 + z * z / n), (middle + half) / (1 + z * z / n)


@torch.no_grad()
def cross(policy, kind: str, path, model, mesh: Mesh, terrains: list[str], args) -> list[dict]:
    names = np.repeat(terrains, args.walks)
    robots = Robots(model, [model.key(f"{name}_{args.level}").id for name in names], args.seed, args.threads)
    n, device = robots.n, args.device
    torch.manual_seed(args.seed)
    source = MAPS[kind](path, mesh, n, device, args.drift)
    points = query_points(QueryCfg(), device)
    ahead = points[:, 0] > 0.3
    history, action = np.zeros((n, 6, 45), np.float32), np.zeros((n, 12))
    fallen, crossed, far = np.zeros(n, bool), np.zeros(n, bool), np.zeros(n)
    counts = torch.zeros(n, 2, 4, device=device)  # near and ahead: deep and found, deep, false, not deep
    has_map = torch.ones(n, 1, device=device)
    for step in range(round(args.seconds / 0.02)):
        position, rotation, lowest = robots.read()
        far = np.where(fallen | crossed, far, np.maximum(far, np.abs(position[:, :2] - robots.middle).max(1)))
        fallen |= ~crossed & ((lowest < -0.2) | (position[:, 2] < 0.17) | (rotation[:, 2, 2] < 0.5))
        crossed |= ~fallen & (far > 3.7)
        active = ~(fallen | crossed)
        if not active.any():
            break
        yaw = np.arctan2(rotation[:, 1, 0], rotation[:, 0, 0])
        walking = float(step >= STAND)
        turn = 0.5 * walking * ((robots.heading - yaw + np.pi) % (2 * np.pi) - np.pi)
        command = np.stack((np.full(n, args.speed * walking), np.zeros(n), turn), 1)
        obs = robots.observe(rotation, command, action)
        history = np.concatenate((obs[:, None], history[:, :-1]), 1)

        def tensor(x):
            return torch.tensor(x, dtype=torch.float32, device=device)

        pose = {
            "position": tensor(position), "yaw": tensor(yaw),
            "pitch": tensor(np.arcsin(np.clip(-rotation[:, 2, 0], -1.0, 1.0))),
            "roll": tensor(np.arctan2(rotation[:, 2, 1], rotation[:, 2, 2])),
        }  # fmt: skip
        c, s = pose["yaw"].cos()[:, None], pose["yaw"].sin()[:, None]
        world = torch.stack((c * points[:, 0] - s * points[:, 1], s * points[:, 0] + c * points[:, 1]), -1)
        truth = (mesh.height(world + pose["position"][:, None, :2]) - pose["position"][:, 2:]).clamp(-1.0, 0.6)
        height, deviation = source.step(pose, tensor(obs), truth)
        if step >= WARM_UP:
            deep, said, on = truth < DEEP, height < DEEP, torch.tensor(active, device=device)[:, None]
            for k, cells in enumerate((~ahead, ahead)):
                sums = [(x & on)[:, cells].sum(1) for x in (deep & said, deep, said & ~deep, ~deep)]
                counts[:, k] += torch.stack(sums, 1)
        action = policy(tensor(history.reshape(n, -1)), height, has_map, deviation)[0].double().cpu().numpy()
        robots.walk(np.flatnonzero(active), action)

    rows = []
    for name in terrains:
        mine = names == name
        low, high = interval(int(crossed[mine].sum()), int(mine.sum()))
        total = counts[torch.tensor(mine, device=device)].sum(0)
        rows.append({
            "map": kind if path is None else f"{kind}:{path}", "terrain": name, "level": args.level, "walks": int(mine.sum()),
            "crossed": float(crossed[mine].mean()), "low": low, "high": high, "fallen": float(fallen[mine].mean()),
            "distance": float(far[mine].mean()), "crossed_each": crossed[mine].tolist(),
            "deep_found_near": (total[0, 0] / total[0, 1].clamp_min(1)).item(),
            "deep_found_ahead": (total[1, 0] / total[1, 1].clamp_min(1)).item(),
            "deep_false_near": (total[0, 2] / total[0, 3].clamp_min(1)).item(),
            "deep_false_ahead": (total[1, 2] / total[1, 3].clamp_min(1)).item(),
        })  # fmt: skip
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("policy", type=Path, help="model_*.pt of a policy with a map")
    parser.add_argument("--scene", type=Path, required=True)
    parser.add_argument("--map", nargs="+", default=["true"], help="true, fusion:PATH or learned:PATH")
    parser.add_argument("--terrains", nargs="+", default=["gaps", "beams", "stones"])
    parser.add_argument("--level", type=int, default=5)
    parser.add_argument("--walks", type=int, default=50, help="per terrain")
    parser.add_argument("--speed", type=float, default=0.6)
    parser.add_argument("--seconds", type=float, default=8.4)
    parser.add_argument("--drift", type=float, default=0.0, help="error of the position for fusion, m per m walked on every axis")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--threads", type=int, default=6)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--out", type=Path, help="json file for the results")
    args = parser.parse_args()
    maps = []
    for text in args.map:
        kind, _, path = text.partition(":")
        if kind not in MAPS or (kind == "true") != (path == ""):
            parser.error(f"--map {text} is not true, fusion:PATH or learned:PATH.")
        maps.append((kind, path or None))

    policy = PolicyWithMap(str(args.policy)).to(args.device)
    policy._attention = lambda *_: None  # only for drawings, and for one robot
    model = mujoco.MjModel.from_xml_path(str(args.scene))
    mesh = Mesh(*ground_mesh(model), args.device)
    rows = []
    for kind, path in maps:
        begin = time.time()
        new = cross(policy, kind, path, model, mesh, args.terrains, args)
        rows += new
        print(f"{kind} {path or ''}  ({time.time() - begin:.0f} s)")
        for r in new:
            print(f"  {r['terrain']:12s} level {r['level']}: crossed {100 * r['crossed']:3.0f} % "
                  f"({100 * r['low']:.0f} to {100 * r['high']:.0f}), fallen {100 * r['fallen']:3.0f} %, "
                  f"{r['walks']} walks; deep ground found, near / ahead: {100 * r['deep_found_near']:.0f} % / "
                  f"{100 * r['deep_found_ahead']:.0f} %, false {100 * r['deep_false_near']:.1f} % / "
                  f"{100 * r['deep_false_ahead']:.1f} %", flush=True)  # fmt: skip
    if args.out:
        args.out.write_text(json.dumps(rows, indent=1))


if __name__ == "__main__":
    main()
