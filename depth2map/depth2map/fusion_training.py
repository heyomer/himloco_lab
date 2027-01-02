"""Training of the two estimators and their selector (m02) on robots that walk with a blind policy."""

import math
from dataclasses import asdict

import torch

from .config import Config
from .deception import CLEAN, GRASS, WATER, WORKING, DeceptionCfg, DeceptiveCamera
from .estimators import MapSharpener, TerrainEstimator, drift, estimator_loss, prepare_images, sharp_loss
from .footholds import steppable_cells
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


ENTRY_WEIGHT = 5.0
DEEP = -0.349 - 0.15
"""Height of the ground relative to the base [m] below which it counts as deep."""
SHARP_INPUTS = ("height", "variance", "camera", "camera_log_variance", "blind", "trust")


def _foot_inside(data, below: float = -0.03) -> torch.Tensor:
    """Whether (T, B) a foot is more than 3 cm below the surface of the grass that the camera sees."""
    return ((data["foot_gap"] < below) & data["foot_covered"]).any(-1)


class FusionTrainer:
    def __init__(self, source, map_net: MapNet, cfg: Config, deception: DeceptionCfg | None = None,
                 learning_rate: float = 1e-3, iterations: int = 3000, grid_memory: bool = False):
        self.source, self.map_net, self.cfg = source, map_net.eval().requires_grad_(False), cfg
        self.device = source.device
        self.camera = DeceptiveCamera(cfg, source.mesh, source.num_envs, self.device, deception)
        self.net = TerrainEstimator(cfg.query, cfg.grid, grid_memory=grid_memory).to(self.device)
        self.sharpener = MapSharpener(cfg.query).to(self.device)
        self.learning_rate, self.iterations = learning_rate, iterations
        self._start_optimizer(1.0)
        self.memory = self.net.start(source.num_envs, self.device)
        self._start_entries()

    def _start_optimizer(self, old: float):
        """``old`` is the share of the learning rate for the parts that an earlier run has already trained."""
        camera = [p for k, p in self.net.named_parameters() if k.startswith("camera_")]
        others = [p for k, p in self.net.named_parameters() if not k.startswith("camera_")]
        groups = [{"params": [*camera, *self.sharpener.parameters()]}, {"params": others, "lr": old * self.learning_rate}]
        self.optimizer = torch.optim.AdamW(groups, lr=self.learning_rate, weight_decay=1e-4)
        self.schedule = torch.optim.lr_scheduler.LambdaLR(
            self.optimizer, lambda i: max(0.05, 0.5 * (1.0 + math.cos(math.pi * min(1.0, i / self.iterations))))
        )

    def _start_entries(self):
        # Steps since a foot was last inside the grass, and steps that still count more.
        self.quiet = torch.zeros(self.source.num_envs, device=self.device)
        self.watch = torch.zeros(self.source.num_envs, device=self.device)

    def load(self, path):
        """Continue with the networks of an earlier run. One from before the sharpener has none to load, and the camera
        estimator starts anew if the earlier one had the other kind of memory."""
        state = torch.load(path, map_location=self.device, weights_only=True)
        weights, own = state["model"], self.net.state_dict()
        if weights.keys() != own.keys():
            weights = {k: v for k, v in weights.items() if not k.startswith("camera_")}
            weights |= {k: v for k, v in own.items() if k.startswith("camera_")}
            # The new memory finds its way with the motion that the old parts feel, so they may only change slowly.
            self._start_optimizer(0.1)
        self.net.load_state_dict(weights)
        if "sharpener" in state:
            self.sharpener.load_state_dict(state["sharpener"])

    def _entry_weight(self, batch, still: int = 25, watch: int = 25) -> torch.Tensor:
        """Weight (T, B) of the steps: ``ENTRY_WEIGHT`` for half a second after a foot has gone below the seen surface of
        the grass for the first time in half a second, otherwise 1."""
        inside, rows = _foot_inside(batch), []
        for now, start in zip(inside, batch["started"]):
            self.quiet = torch.where(start, 0.0, self.quiet)
            self.watch = torch.where(start, 0.0, self.watch)
            self.watch = torch.where(now & (self.quiet >= still), float(watch), self.watch)
            self.quiet = torch.where(now, 0.0, self.quiet + 1.0)
            rows.append(torch.where(self.watch > 0.0, ENTRY_WEIGHT, 1.0))
            self.watch = (self.watch - 1.0).clamp_min(0.0)
        return torch.stack(rows)

    def use(self, source):
        """Continue with other robots, for a test. Returns what has to be given to ``restore``."""
        old = self.source, self.camera, self.memory, self.quiet, self.watch
        self.source = source
        self.camera = DeceptiveCamera(self.cfg, source.mesh, source.num_envs, self.device, self.camera.d)
        self.memory = self.net.start(source.num_envs, self.device)
        self._start_entries()
        return old

    def restore(self, old):
        self.source, self.camera, self.memory, self.quiet, self.watch = old

    def _to_world(self, xy, data):
        c, s = data["yaw"].cos().unsqueeze(1), data["yaw"].sin().unsqueeze(1)
        x, y = xy[..., 0], xy[..., 1]
        return torch.stack((c * x - s * y, s * x + c * y), -1) + data["position"][:, None, :2]

    @torch.no_grad()
    def rollout(self, steps: int) -> dict[str, torch.Tensor]:
        """Let the robots walk and record what the networks may see and what they should say."""
        rows, images, at_step, at_env, delay = [], [], [], [], []
        points = self.net.points.expand(self.source.num_envs, -1, -1)
        for t in range(steps):
            data = self.source.step()
            pose = [data[k] for k in ("position", "roll", "pitch", "yaw")]
            ids, grids = self.camera.step(*pose, data["started"])
            images.append(prepare_images(self.map_net, grids))
            at_env.append(ids)
            delay.append(self.camera.delay[ids])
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
        return out | {"images": torch.cat(images), "step": torch.cat(at_step), "env": torch.cat(at_env),
                      "delay": torch.cat(delay)}  # fmt: skip

    def _forward(self, batch, memory):
        return self.net(batch["obs"], batch["started"], batch["images"], batch["step"], batch["env"], memory, batch["delay"])

    @staticmethod
    def _robots(batch, ids: torch.Tensor):
        """The part of a rollout that belongs to some robots."""
        place = torch.full((batch["obs"].shape[1],), -1, dtype=torch.long, device=ids.device)
        place[ids] = torch.arange(len(ids), device=ids.device)
        keep = (place[batch["env"]] >= 0).nonzero().squeeze(1)
        part = {k: batch[k][:, ids] for k in ("obs", "started", "ground", "seen", "state", "weight")}
        return part | {"images": batch["images"][keep], "step": batch["step"][keep], "env": place[batch["env"][keep]],
                       "delay": batch["delay"][keep]}  # fmt: skip

    def train_step(self, steps: int = 50, minibatches: int = 4) -> dict[str, float]:
        """One second of walking and one pass over it. The robots are split, because every robot needs a whole second."""
        batch, total = self.rollout(steps), {}
        batch["weight"] = self._entry_weight(batch)
        n = batch["obs"].shape[1]
        after = [m.clone() for m in self.memory]
        for ids in torch.randperm(n, device=self.device).chunk(minibatches):
            part = self._robots(batch, ids)
            out, memory = self._forward(part, tuple(m[ids] for m in self.memory))
            loss, parts = estimator_loss(out, part["ground"], part["seen"], part["state"], part["weight"],
                                         part["started"] if self.net.grid_memory else None)  # fmt: skip
            # The images come every fifth step, so more maps of the same second would add little.
            maps = {k: out[k][::5].detach().flatten(0, 1) for k in SHARP_INPUTS}
            parts["sharp"] = sharp_loss(*self.sharpener(maps), part["ground"][::5].flatten(0, 1))
            loss = loss + parts["sharp"]
            self.optimizer.zero_grad(set_to_none=True)
            loss.backward()
            for module in (self.net, self.sharpener):
                norm = torch.nn.utils.clip_grad_norm_(module.parameters(), 1.0)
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
        """Mean errors in cm and trust in percent on new data, by what the camera went through. Only sums are kept of the
        maps, as those of all chunks together do not fit next to the simulation on a GPU."""
        ahead = self.net.points[:, 0] > 0.3
        parts = (("near", ~ahead), ("ahead", ahead))
        sums, counts, keep = {}, {}, []

        def add(name, total, count):
            sums[name] = sums.get(name, 0.0) + total.double()
            counts[name] = counts.get(name, 0) + count

        for _ in range(chunks):
            data = self.rollout(steps)
            self._entry_weight(data)
            out, self.memory = self._forward(data, self.memory)
            maps = {"camera": out["camera"], "blind": out["blind"], "both": out["height"]}
            maps["sharp"] = torch.stack([self.sharpener({k: out[k][t] for k in SHARP_INPUTS})[0] for t in range(steps)])
            ground, trust = data["ground"], out["trust"]
            works = data["camera_state"] == WORKING
            groups = {
                "clean": (data["kind"] == CLEAN) & works,
                "grass": (data["kind"] == GRASS) & data["inside"] & works,
                "water": (data["kind"] == WATER) & data["inside"] & works,
                "failed": (data["kind"] == CLEAN) & ~works,
            }
            clean = groups["clean"]
            # Where the ground is not level: the places that the feet have to avoid.
            edges = ~steppable_cells(ground.flatten(0, 1), self.sharpener.num_y, self.sharpener.num_x).view_as(ground)
            edges &= clean.unsqueeze(-1)
            # Ground 15 cm and more below the feet of a standing robot, where the camera works and nothing covers the ground.
            deep = ground[clean] < DEEP
            for k, height in maps.items():
                error = 100.0 * (height - ground).abs()
                for name, mask in groups.items():
                    for part, cells in parts:
                        chosen = error[mask][:, cells]
                        add(f"{name}/{part}/{k}", chosen.sum(), chosen.numel())
                if k not in ("both", "sharp"):
                    continue
                add(f"edges/{k}", error[edges].sum(), int(edges.sum()))
                said = height[clean] < DEEP
                for part, cells in parts:
                    truth, told = deep[:, cells], said[:, cells]
                    add(f"holes/{part}/{k} found %", 100.0 * (told & truth).sum(), int(truth.sum()))
                    add(f"holes/{part}/{k} false %", 100.0 * (told & ~truth).sum(), int((~truth).sum()))
            for name, mask in groups.items():
                for part, cells in parts:
                    chosen = 100.0 * trust[mask][:, cells]
                    add(f"{name}/{part}/trust", chosen.sum(), chosen.numel())
            keep.append({
                "started": data["started"], "state": data["state"], "velocity": out["velocity"],
                "foot_inside": _foot_inside(data),
                "trust": trust[..., ahead].mean(-1), "error": 100.0 * (out["height"] - ground)[..., ahead].abs().mean(-1),
                "fooled": (data["seen"] - ground)[..., ahead].abs().mean(-1),
            })  # fmt: skip
            del data, out, maps, ground, trust, error, height, edges, deep, said, chosen
        holes = counts["holes/near/sharp found %"] + counts["holes/ahead/sharp found %"] > 0
        result = {}
        for name, total in sums.items():
            if name.startswith("holes/"):
                if holes:
                    result[name] = total.item() / max(1, counts[name])
            elif counts[name]:
                result[name] = total.item() / counts[name]
            elif name.startswith("edges/"):
                result[name] = float("nan")
        data = {k: torch.cat([row[k] for row in keep]) for k in keep[0]}
        way, whole = drift(data["velocity"], data["state"][..., :3] / 2.0, data["started"], steps=50)
        if whole.any():
            result["drift/after 1 s cm"] = 100.0 * way[whole].norm(dim=-1).median().item()
            result["drift/after 1 s P90 cm"] = 100.0 * way[whole].norm(dim=-1).quantile(0.9).item()
            # An error that always has the same direction does more harm than its size says.
            result["drift/forward after 1 s cm"] = 100.0 * way[whole][:, 0].mean().item()
        return result | self._reaction(data)

    @staticmethod
    def _reaction(data, still: int = 25, watch: int = 25, fooled: float = 0.04) -> dict[str, float]:
        """What happens around the first step into grass, when a foot goes below the seen surface after half a second
        without that. An entry counts if the camera is fooled about the ground ahead by more than 4 cm on average, at the
        entry and half a second later. This does not depend on the networks, so runs can be compared. The trust is that in
        the ground ahead: near the legs it is low anyway, as they know that ground themselves."""
        inside, trust, error = data["foot_inside"], data["trust"], data["error"]
        wrong = data["fooled"] > fooled
        entries = []
        for b in range(inside.shape[1]):
            for t in inside[:, b].nonzero().squeeze(1).tolist():
                if t < still or t + watch > len(inside) or inside[t - still : t, b].any():
                    continue
                if data["started"][t - still : t + watch, b].any() or not (wrong[t, b] and wrong[t + watch - 1, b]):
                    continue
                entries.append((t, b))
        if not entries:
            return {}
        result, (t, b) = {"entry/count": float(len(entries))}, torch.tensor(entries, device=inside.device).unbind(1)
        for name, step in (("before", -1), ("after 40 ms", 2), ("after 480 ms", watch - 1)):
            result[f"entry/distrust {name} %"] = 100.0 * (trust[t + step, b] < 0.5).float().mean().item()
            result[f"entry/error {name} cm"] = error[t + step, b].mean().item()
        return result

    def save(self, path, iteration: int):
        torch.save(
            {"model": self.net.state_dict(), "sharpener": self.sharpener.state_dict(), "map_net": self.map_net.state_dict(), "channels": self.map_net.channels,
             "config": asdict(self.cfg), "deception": asdict(self.camera.d), "iteration": iteration,
             "grid_memory": self.net.grid_memory},
            path,
        )  # fmt: skip


def table(result: dict[str, float]) -> str:
    """The evaluation as text: errors near the robot / ahead of it."""
    lines = [f"  {'error in cm':10s}{'camera':>14s}{'blind':>14s}{'both':>14s}{'sharp':>14s}{'trust %':>14s}   (near / ahead)"]
    for name in ("clean", "grass", "water", "failed"):
        if f"{name}/near/both" in result:
            cells = [f"{result[f'{name}/near/{k}']:5.1f} /{result[f'{name}/ahead/{k}']:5.1f}" for k in ("camera", "blind", "both", "sharp", "trust")]
            lines.append(f"  {name:10s}" + "".join(f"{c:>14s}" for c in cells))
    lines.append(f"  edges on clean ground: both {result['edges/both']:.1f}, sharp {result['edges/sharp']:.1f}")
    if "drift/after 1 s cm" in result:
        lines.append(f"  motion felt by the legs, error after 1 s: {result['drift/after 1 s cm']:.1f} cm, "
                     f"in every tenth case more than {result['drift/after 1 s P90 cm']:.1f} cm, "
                     f"on average {result['drift/forward after 1 s cm']:+.1f} cm forward")  # fmt: skip
    if "holes/near/sharp found %" in result:
        parts = [f"{k} " + " / ".join(f"{result[f'holes/{p}/{k} found %']:.0f} % ({result[f'holes/{p}/{k} false %']:.1f} % false)"
                                      for p in ("near", "ahead")) for k in ("both", "sharp")]  # fmt: skip
        lines.append("  deep ground found, near / ahead: " + ", ".join(parts))
    if "entry/count" in result:
        times = ("before", "after 40 ms", "after 480 ms")
        distrust = ", ".join(f"{result[f'entry/distrust {k} %']:.0f} % {k}" for k in times)
        error = " / ".join(f"{result[f'entry/error {k} cm']:.1f}" for k in times)
        lines.append(f"  first step into grass, {result['entry/count']:.0f} times: no trust in {distrust}; error ahead {error} cm")
    return "\n".join(lines)
