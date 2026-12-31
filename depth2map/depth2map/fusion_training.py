"""Training of the two estimators and their selector (m02) on robots that walk with a blind policy."""

from dataclasses import asdict

import torch

from .config import Config
from .deception import CLEAN, GRASS, WATER, WORKING, DeceptionCfg, DeceptiveCamera
from .estimators import TerrainEstimator, estimator_loss, prepare_images
from .model import MapNet
from .raycast import Mesh
from .robot import feet_in_base, roll_pitch_yaw, soles_from_gravity


class RecordedWalks:
    """Robots of ``scripts/record_walks.py``. A source gives every robot the next 0.02 s with ``step``."""

    def __init__(self, path, device: str, repeat: int = 1):
        import numpy as np

        with np.load(path) as file:
            data = {k: file[k] for k in file.files}
        self.device, self.mesh = device, Mesh(data["vertices"], data["faces"], device)
        self.obs, self.pose, self.state = (torch.tensor(data[k], device=device) for k in ("obs", "pose", "state"))
        self.started = torch.tensor(data["started"], device=device)
        self.num_envs, self.length = len(self.obs) * repeat, self.obs.shape[1]
        self.walk = torch.arange(self.num_envs, device=device) % len(self.obs)
        # Every copy of a walk starts somewhere else.
        self.time = torch.randint(self.length, (self.num_envs,), device=device)
        self.fresh = torch.ones(self.num_envs, dtype=torch.bool, device=device)
        self.offset = torch.zeros(self.num_envs, 45, device=device)
        noise = [0.0] * 3 + [0.05] * 3 + [0.05] * 3 + [0.01] * 12 + [0.075] * 12 + [0.0] * 12
        offset = [0.0] * 6 + [0.01] * 3 + [0.01] * 12 + [0.0] * 24
        self.noise, self.offsets = torch.tensor(noise, device=device), torch.tensor(offset, device=device)

    def step(self) -> dict[str, torch.Tensor]:
        index = self.walk, self.time
        started = self.started[index] | self.fresh
        self.offset = torch.where(started.unsqueeze(1), torch.randn_like(self.offset) * self.offsets, self.offset)
        obs, pose = self.obs[index], self.pose[index]
        roll, pitch, yaw = roll_pitch_yaw(pose[:, 3:])
        out = {
            "obs": obs + self.offset + (2.0 * torch.rand_like(obs) - 1.0) * self.noise, "state": self.state[index],
            "position": pose[:, :3], "roll": roll, "pitch": pitch, "yaw": yaw, "started": started,
        }  # fmt: skip
        self.time = self.time + 1
        self.fresh = self.time >= self.length
        self.time = torch.where(self.fresh, 0, self.time)
        return out


class FusionTrainer:
    def __init__(self, source, map_net: MapNet, cfg: Config, deception: DeceptionCfg | None = None,
                 learning_rate: float = 1e-3, iterations: int = 3000):
        self.source, self.map_net, self.cfg = source, map_net.eval().requires_grad_(False), cfg
        self.device = source.device
        self.camera = DeceptiveCamera(cfg, source.mesh, source.num_envs, self.device, deception)
        self.net = TerrainEstimator(cfg.query, cfg.grid).to(self.device)
        self.optimizer = torch.optim.AdamW(self.net.parameters(), lr=learning_rate, weight_decay=1e-4)
        self.schedule = torch.optim.lr_scheduler.LambdaLR(
            self.optimizer, lambda i: max(0.05, 0.5 * (1.0 + torch.cos(torch.tensor(3.1416 * min(1.0, i / iterations))).item()))
        )
        self.memory = self.net.start(source.num_envs, self.device)

    def use(self, source):
        """Continue with other robots, for a test. Returns what has to be given to ``restore``."""
        old = self.source, self.camera, self.memory
        self.source = source
        self.camera = DeceptiveCamera(self.cfg, source.mesh, source.num_envs, self.device, self.camera.d)
        self.memory = self.net.start(source.num_envs, self.device)
        return old

    def restore(self, old):
        self.source, self.camera, self.memory = old

    def _to_world(self, xy, data):
        c, s = data["yaw"].cos().unsqueeze(1), data["yaw"].sin().unsqueeze(1)
        x, y = xy[..., 0], xy[..., 1]
        return torch.stack((c * x - s * y, s * x + c * y), -1) + data["position"][:, None, :2]

    @torch.no_grad()
    def rollout(self, steps: int) -> dict[str, torch.Tensor]:
        """Let the robots walk and record what the networks may see and what they should say."""
        rows, images, at_step, at_env = [], [], [], []
        points = self.net.points.expand(self.source.num_envs, -1, -1)
        for t in range(steps):
            data = self.source.step()
            pose = [data[k] for k in ("position", "roll", "pitch", "yaw")]
            ids, grids = self.camera.step(*pose, data["started"])
            images.append(prepare_images(self.map_net, grids))
            at_env.append(ids)
            at_step.append(torch.full_like(ids, t))
            world = self._to_world(points, data)
            z = data["position"][:, 2:3]
            ground = (self.source.mesh.height(world) - z).clamp(-1.0, 0.6)
            soles = soles_from_gravity(feet_in_base(data["obs"][:, 9:21] + self.net.default_joint_pos), data["obs"][:, 6:9])
            foot_world = self._to_world(soles[..., :2], data)
            foot_offset = self.camera.seen_offset(foot_world)
            rows.append({
                "obs": data["obs"], "state": data["state"], "started": data["started"], "ground": ground,
                "seen": (ground + self.camera.seen_offset(world)).clamp(-1.0, 0.6),
                "kind": self.camera.kind.clone(), "camera_state": self.camera.state.clone(),
                "inside": self.camera.covered(data["position"][:, None, :2], torch.arange(len(z), device=self.device))[:, 0],
                "foot_gap": soles[..., 2] - (self.source.mesh.height(foot_world) - z) - foot_offset,
                "foot_covered": foot_offset > 0.0,
            })  # fmt: skip
        out = {k: torch.stack([row[k] for row in rows]) for k in rows[0]}
        return out | {"images": torch.cat(images), "step": torch.cat(at_step), "env": torch.cat(at_env)}

    def _forward(self, batch, memory):
        return self.net(batch["obs"], batch["started"], batch["images"], batch["step"], batch["env"], memory)

    @staticmethod
    def _robots(batch, ids: torch.Tensor):
        """The part of a rollout that belongs to some robots."""
        place = torch.full((batch["obs"].shape[1],), -1, dtype=torch.long, device=ids.device)
        place[ids] = torch.arange(len(ids), device=ids.device)
        keep = (place[batch["env"]] >= 0).nonzero().squeeze(1)
        part = {k: batch[k][:, ids] for k in ("obs", "started", "ground", "seen", "state")}
        return part | {"images": batch["images"][keep], "step": batch["step"][keep], "env": place[batch["env"][keep]]}

    def train_step(self, steps: int = 50, minibatches: int = 4) -> dict[str, float]:
        """One second of walking and one pass over it. The robots are split, because every robot needs a whole second."""
        batch, total = self.rollout(steps), {}
        n = batch["obs"].shape[1]
        after = [m.clone() for m in self.memory]
        for ids in torch.randperm(n, device=self.device).chunk(minibatches):
            part = self._robots(batch, ids)
            out, memory = self._forward(part, tuple(m[ids] for m in self.memory))
            loss, parts = estimator_loss(out, part["ground"], part["seen"], part["state"])
            self.optimizer.zero_grad(set_to_none=True)
            loss.backward()
            norm = torch.nn.utils.clip_grad_norm_(self.net.parameters(), 1.0)
            if not torch.isfinite(norm):
                raise FloatingPointError("The gradient of m02 is not finite.")
            self.optimizer.step()
            for old, new in zip(after, memory):
                old[ids] = new.detach()
            for k, v in parts.items():
                total[k] = total.get(k, 0.0) + v.item() * len(ids) / n
        self.schedule.step()
        self.memory = tuple(after)
        return total

    @torch.no_grad()
    def evaluate(self, chunks: int = 6, steps: int = 50) -> dict[str, float]:
        """Mean errors in cm and trust in percent on new data, by what the camera went through."""
        keep = []
        for _ in range(chunks):
            batch = self.rollout(steps)
            out, self.memory = self._forward(batch, self.memory)
            keep.append({k: batch[k] for k in ("ground", "kind", "camera_state", "inside", "foot_gap", "foot_covered",
                                               "started", "state")} | {k: out[k] for k in ("height", "camera", "blind", "trust")})  # fmt: skip
        data = {k: torch.cat([row[k] for row in keep]) for k in keep[0]}
        works = data["camera_state"] == WORKING
        groups = {
            "clean": (data["kind"] == CLEAN) & works,
            "grass": (data["kind"] == GRASS) & data["inside"] & works,
            "water": (data["kind"] == WATER) & data["inside"] & works,
            "failed": (data["kind"] == CLEAN) & ~works,
        }
        ahead = self.net.points[:, 0] > 0.3
        result = {}
        errors = {k: 100.0 * (data[k] - data["ground"]).abs() for k in ("camera", "blind", "height")}
        for name, mask in groups.items():
            if not mask.any():
                continue
            for part, cells in (("near", ~ahead), ("ahead", ahead)):
                for k, error in errors.items():
                    result[f"{name}/{part}/{'both' if k == 'height' else k}"] = error[mask][:, cells].mean().item()
                result[f"{name}/{part}/trust"] = 100.0 * data["trust"][mask][:, cells].mean().item()
        return result | self._reaction(data, ahead)

    @staticmethod
    def _reaction(data, ahead: torch.Tensor, still: int = 25, watch: int = 25, below: float = -0.03) -> dict[str, float]:
        """How fast the trust in the ground ahead falls once a foot goes below the seen surface of the grass. Near the
        legs the trust is low anyway, as they know that ground themselves."""
        inside = ((data["foot_gap"] < below) & data["foot_covered"]).any(-1)
        trust, contact = data["trust"][..., ahead].mean(-1), ((data["state"][..., 7:11] > 0.5) & data["foot_covered"]).any(-1)
        times, early, count = [], 0, 0
        for b in range(inside.shape[1]):
            for t in inside[:, b].nonzero().squeeze(1).tolist():
                if t < still or t + watch > len(inside) or inside[t - still : t, b].any():
                    continue
                if data["started"][t - still : t + watch, b].any() or trust[t - 1, b] < 0.5:
                    continue
                count += 1
                low = (trust[t : t + watch, b] < 0.5).nonzero().squeeze(1)
                touch = contact[t : t + watch, b].nonzero().squeeze(1)
                if len(low):
                    times.append(20.0 * low[0].item())  # ms
                    early += len(touch) == 0 or low[0].item() <= touch[0].item()
        if not count:
            return {}
        ms = torch.tensor(times).median().item() if times else float("nan")
        return {"entry/count": float(count), "entry/noticed %": 100.0 * len(times) / count, "entry/median ms": ms,
                "entry/before contact %": 100.0 * early / count}  # fmt: skip

    def save(self, path, iteration: int):
        torch.save(
            {"model": self.net.state_dict(), "map_net": self.map_net.state_dict(), "channels": self.map_net.channels,
             "config": asdict(self.cfg), "deception": asdict(self.camera.d), "iteration": iteration},
            path,
        )  # fmt: skip


def table(result: dict[str, float]) -> str:
    """The evaluation as text: errors near the robot / ahead of it."""
    lines = [f"  {'error in cm':10s}{'camera':>14s}{'blind':>14s}{'both':>14s}{'trust %':>14s}   (near / ahead)"]
    for name in ("clean", "grass", "water", "failed"):
        if f"{name}/near/both" in result:
            cells = [f"{result[f'{name}/near/{k}']:5.1f} /{result[f'{name}/ahead/{k}']:5.1f}" for k in ("camera", "blind", "both", "trust")]
            lines.append(f"  {name:10s}" + "".join(f"{c:>14s}" for c in cells))
    if "entry/count" in result:
        lines.append(
            f"  first step into grass: {result['entry/count']:.0f} times, noticed {result['entry/noticed %']:.0f} %, "
            f"median {result['entry/median ms']:.0f} ms, before the foot touches the ground {result['entry/before contact %']:.0f} %"
        )
    return "\n".join(lines)
