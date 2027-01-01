"""Where, when and why robots fall on terrain with holes. Used by scripts/himloco_rsl_rl/diagnose_falls.py."""

from __future__ import annotations

import functools
import torch

import himloco_lab.perception  # noqa: F401  makes depth2map importable
from depth2map.footholds import steppable_ground
from himloco_lab.tasks.locomotion.mdp.curriculums import _terrain_column_names, on_terrain

KINDS = ("stand", "turn", "heading", "arc", "omni")
FACTORS = ("action noise", "pushes", "external force", "map errors")
BELOW = 0.06
"""A sole this far below the ground of the tile has entered a hole [m]."""


def has_factor(env, name: str) -> torch.Tensor:
    """Every factor is switched on for one half of the robots, independently of the others."""
    return (torch.arange(env.num_envs, device=env.device) >> FACTORS.index(name)) % 2 == 1


def only_for(func, factor: str):
    """An event term that acts only on the robots with this factor. It remembers when it last did."""

    @functools.wraps(func)
    def wrapped(env, env_ids, *args, **kwargs):
        if env_ids is None or isinstance(env_ids, slice):
            env_ids = torch.arange(env.num_envs, device=env.device)[slice(None) if env_ids is None else env_ids]
        ids = env_ids[has_factor(env, factor)[env_ids]]
        if factor == "pushes":
            if not hasattr(env, "last_push"):
                env.last_push = torch.full((env.num_envs,), -(10**6), device=env.device)
            env.last_push[ids] = env.common_step_counter
        if len(ids) > 0:
            func(env, ids, *args, **kwargs)

    return wrapped


def exact_maps_without_factor(view, env):
    """The map has no errors for the robots without the factor "map errors"."""
    exact, draw = ~has_factor(env, "map errors"), view._new_errors

    def new_errors(started):
        draw(started)
        view.deviation[exact] = 0.004
        view.error[exact] = 0.0

    view._new_errors = new_errors


class FallDiagnosis:
    """Call ``before`` with the state that the policy saw and ``after`` with the result of the step."""

    def __init__(self, env, view, encoder, terrain_names, foot_ids, foot_radius: float = 0.022, memory: int = 75):
        self.env, self.view, self.encoder, self.memory = env, view, encoder, memory
        self.names = _terrain_column_names(env)
        self.terrain_names = list(terrain_names)
        self.robots = on_terrain(env, terrain_names).nonzero().squeeze(1)
        self.foot_ids, self.foot_radius = foot_ids, foot_radius
        self.factors = torch.stack([has_factor(env, name) for name in FACTORS], dim=1)[self.robots]
        types = env.scene.terrain.terrain_types[self.robots]
        self.terrain = torch.tensor([self.terrain_names.index(self.names[i]) for i in types.tolist()], device=env.device)
        self.past: list[dict[str, torch.Tensor]] = []
        self.events: list[dict] = []
        self.exposure: dict[tuple, float] = {}
        self.contact_gap: list[torch.Tensor] = []
        self.contact_on_hole = self.contacts = self.inside_ground = 0
        self.friction, self.mass = self._bodies()

    def _bodies(self):
        """Lowest static friction of the feet, and the mass of every robot."""
        none = torch.full((len(self.robots),), float("nan"))
        try:
            physx = self.env.scene["robot"].root_physx_view
            materials = physx.get_material_properties()[self.robots.cpu()]
            return materials[..., 0].amin(dim=1), physx.get_masses()[self.robots.cpu()].sum(dim=1)
        except Exception as error:  # a different version of Isaac Sim, the rest is still useful
            print(f"[WARNING] No friction and mass: {error}")
            return none, none.clone()

    def _tile(self, xy: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Row and column of the tile at world points (..., 2)."""
        cfg = self.env.scene.terrain.cfg.terrain_generator
        size = xy.new_tensor(cfg.size)
        shape = xy.new_tensor((cfg.num_rows, cfg.num_cols))
        row, col = torch.floor(xy / size + 0.5 * shape).unbind(-1)
        return row.long(), col.long()

    def before(self, seen: dict, landing: torch.Tensor):
        """``seen`` is the view of the policy, ``landing`` (B, 4, 2) the predicted landing points in the heading frame."""
        env, i = self.env, self.robots
        data = env.scene["robot"].data
        soles = data.body_pos_w[i][:, self.foot_ids].clone()
        soles[..., 2] -= self.foot_radius
        part = {k: seen[k][i] for k in ("height", "base", "cos", "sin")}
        ground = self.view.mesh.height(soles[..., :2])
        origin = env.scene.env_origins[i]
        command = env.command_manager.get_term("base_velocity")
        contact = env.scene.sensors["contact_forces"].in_contact[i]
        now = {
            "soles": soles,
            "ground": ground,
            "view": part | {"height": part["height"].half()},
            "landing": self.view.to_world(landing[i], part),
            "contact": contact,
            "base": data.root_link_pose_w[i, :3].clone(),
            "origin": origin.clone(),
            "level": env.scene.terrain.terrain_levels[i].clone(),
            "command": command.vel_command_b[i].clone(),
            "kind": command.kind[i].clone(),
            "age": env.episode_length_buf[i].clone(),
        }
        self.past = (self.past + [now])[-self.memory :]
        self._count(now)
        # Do the simulator and the mesh of the map agree about the ground below the feet?
        low = ground < origin[:, 2:] - 0.3
        gap = soles[..., 2] - ground
        self.contact_gap.append(gap[contact & ~low][:200].cpu())
        self.contacts += int(contact.sum())
        self.contact_on_hole += int((contact & low & (soles[..., 2] > origin[:, 2:] - BELOW)).sum())
        self.inside_ground += int((~low & (gap < -0.05)).sum())

    def _groups(self, now: dict) -> dict[str, torch.Tensor]:
        """Integer labels of every robot, for the exposure and the falls."""
        row, col = self._tile(now["base"][:, :2])
        home_row, home_col = self._tile(now["origin"][:, :2])
        pushed = getattr(self.env, "last_push", None)
        since = 10**6 if pushed is None else self.env.common_step_counter - pushed[self.robots]
        labels = {
            "terrain": self.terrain,
            "command": now["kind"],
            "level": now["level"],
            "seconds in episode": (now["age"] * self.env.step_dt / 2.0).long().clamp(max=9) * 2,
            "tiles from start": torch.maximum((row - home_row).abs(), (col - home_col).abs()).clamp(max=3),
            "within 1.5 s of a push": (torch.as_tensor(since, device=self.env.device) < 75).long().expand(len(row)),
            "friction": (self.friction.to(row.device).nan_to_num(0.0) * 5).long().clamp(0, 6),
        }
        return labels | {name: self.factors[:, k].long() for k, name in enumerate(FACTORS)}

    def _count(self, now: dict):
        for name, label in self._groups(now).items():
            for value, count in zip(*(x.tolist() for x in label.unique(return_counts=True))):
                key = (name, value)
                self.exposure[key] = self.exposure.get(key, 0.0) + count * self.env.step_dt

    def after(self, reasons: dict[str, torch.Tensor]):
        """``reasons`` maps the name of a termination to the robots (B) that it ended in this step."""
        fell = torch.stack([v for v in reasons.values()]).any(0)[self.robots]
        if not fell.any():
            return
        groups = {k: v.cpu() for k, v in self._groups(self.past[-1]).items()}
        for b in fell.nonzero().squeeze(1).tolist():
            robot = int(self.robots[b])
            age = int(self.past[-1]["age"][b])
            steps = self.past[-min(len(self.past), age + 1) :]
            deep = torch.stack([s["origin"][b, 2] - s["soles"][b, :, 2] for s in steps]) > BELOW  # (T, 4)
            # The foot that has been below the ground for the longest time up to now.
            unbroken = deep.flip(0).long().cumprod(0).sum(0)
            foot = int(unbroken.argmax())
            duration = int(unbroken[foot])
            event = {
                "robot": robot,
                "reason": "+".join(k for k, v in reasons.items() if v[robot]),
                "groups": {k: int(v[b]) for k, v in groups.items()},
                "time": age * self.env.step_dt,
                "command": steps[-1]["command"][b].tolist(),
                "friction": float(self.friction[b]),
                "mass": float(self.mass[b]),
                "base": (steps[-1]["base"][b] - steps[-1]["origin"][b]).tolist(),
                "foot": foot if duration else -1,
            }
            if duration:
                entry = steps[-duration]
                earlier = steps[max(0, len(steps) - duration - 5)]
                at = entry["soles"][b, foot, :2]
                row, col = (int(x) for x in self._tile(at))
                inside = 0 <= col < len(self.names)
                origins = self.env.scene.terrain.terrain_origins
                centre = origins[row, col, :2] if inside and 0 <= row < len(origins) else at
                before_entry = steps[max(0, len(steps) - duration - 4) : len(steps) - duration]
                event |= {
                    "seconds from entry to fall": duration * self.env.step_dt,
                    "tile": self.names[col] if inside else "outside",
                    "place in tile": (at - centre).tolist(),
                    "true ground": float(entry["ground"][b, foot] - entry["origin"][b, 2]),
                    "seen ground": self._seen(earlier, b, at),
                    "distance to solid ground": self._to_solid(at, entry["origin"][b, 2]),
                    "slipped": any(bool(s["contact"][b, foot]) for s in before_entry),
                    "landing error": float((earlier["landing"][b, foot] - at).norm()),
                    "planned landing steppable": bool(
                        steppable_ground(self.view.mesh.height, earlier["landing"][b, foot].view(1, 1, 2))[0, 0]
                    ),
                }
            self.events.append(event)

    def _seen(self, past: dict, b: int, at: torch.Tensor) -> float:
        """Height of a world point in the map that the policy had then, relative to the ground of the tile."""
        view = {k: v[b] for k, v in past["view"].items()}
        x, y = at - view["base"]
        local = torch.stack((view["cos"] * x + view["sin"] * y, view["cos"] * y - view["sin"] * x)).view(1, 1, 2)
        height = self.encoder.look_up(view["height"].float().unsqueeze(0), local)
        return float(height + past["base"][b, 2] - past["origin"][b, 2])

    def _to_solid(self, at: torch.Tensor, level: torch.Tensor) -> float:
        """Horizontal distance from a point to the nearest ground that is not a hole [m]."""
        angle = torch.arange(16, device=at.device) * (torch.pi / 8)
        out = torch.arange(0, 31, device=at.device) * 0.01
        points = at + out.view(-1, 1, 1) * torch.stack((angle.cos(), angle.sin()), dim=-1)
        solid = (self.view.mesh.height(points.view(1, -1, 2)).view(31, 16) > level - 0.3).any(1)
        return float(out[solid.float().argmax()]) if solid.any() else float("inf")

    def report(self) -> str:
        labels = {
            "terrain": self.terrain_names,
            "command": KINDS,
            "within 1.5 s of a push": ("no", "yes"),
            "friction": [f"{k / 5:.1f}-{(k + 1) / 5:.1f}" for k in range(7)],
        } | {name: ("off", "on") for name in FACTORS}
        seconds = sum(v for (name, _), v in self.exposure.items() if name == "terrain")
        lines = [f"{len(self.events)} falls of {len(self.robots)} robots on holes in {seconds:.0f} robot seconds"]
        lines.append(f"{100 * len(self.events) / max(seconds, 1e-6):.2f} falls in 100 s. Falls in 100 s by group (number of falls):")
        for name in dict.fromkeys(k for k, _ in self.exposure):
            parts = []
            for value in sorted(v for k, v in self.exposure if k == name):
                falls = sum(e["groups"][name] == value for e in self.events)
                text = labels[name][value] if name in labels else value
                parts.append(f"{text}: {100 * falls / self.exposure[(name, value)]:.2f} ({falls})")
            lines.append(f"  {name}: " + ", ".join(parts))
        gap = torch.cat(self.contact_gap) if self.contact_gap else torch.zeros(1)
        q = [100 * torch.quantile(gap[:1_000_000], x).item() for x in (0.01, 0.5, 0.99)] if len(gap) else [0.0] * 3
        lines.append(
            f"Feet in contact are {q[0]:.1f} / {q[1]:.1f} / {q[2]:.1f} cm above the mesh (1 %, median, 99 %). "
            f"{100 * self.contact_on_hole / max(1, self.contacts):.2f} % of the contacts are above a hole at ground level, "
            f"{self.inside_ground} times a foot was inside solid ground."
        )
        if not self.events:
            return "\n".join(lines)

        def share(items, test):
            return f"{100 * sum(bool(test(e)) for e in items) / max(1, len(items)):.0f} %"

        for reason in sorted({e["reason"] for e in self.events}):
            lines.append(f"  ended by {reason}: {sum(e['reason'] == reason for e in self.events)}")
        entered = [e for e in self.events if e["foot"] >= 0]
        lines.append(f"A foot was in a hole in {share(self.events, lambda e: e['foot'] >= 0)} of the falls. Of these:")
        if entered:
            def median(key):
                return sorted(e[key] for e in entered)[len(entered) // 2]

            tiles = {}
            for e in entered:
                tiles[e["tile"]] = tiles.get(e["tile"], 0) + 1
            lines += [
                f"  the mesh has solid ground there: {share(entered, lambda e: e['true ground'] > -0.3)}",
                f"  the map showed solid ground there 0.1 s before: {share(entered, lambda e: e['seen ground'] > -0.3)}",
                f"  the foot slipped or rolled off an edge: {share(entered, lambda e: e['slipped'])}",
                f"  the predicted landing was on steppable ground: {share(entered, lambda e: e['planned landing steppable'])}",
                f"  median distance to solid ground {100 * median('distance to solid ground'):.0f} cm, "
                f"to the predicted landing {100 * median('landing error'):.0f} cm, "
                f"from entry to fall {median('seconds from entry to fall'):.2f} s",
                f"  foot FL, FR, RL, RR: {[sum(e['foot'] == k for e in entered) for k in range(4)]}, terrain below it: {tiles}",
            ]
        lines.append("Examples:")
        for e in self.events[:: max(1, len(self.events) // 12)][:12]:
            lines.append("  " + ", ".join(f"{k} {_short(v)}" for k, v in e.items() if k != "groups"))
        return "\n".join(lines)


def _short(value):
    if isinstance(value, float):
        return f"{value:.2f}"
    return "[" + " ".join(f"{v:.2f}" for v in value) + "]" if isinstance(value, list) else value
