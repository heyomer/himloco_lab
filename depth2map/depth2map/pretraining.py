"""Training of the map encoder and the footholds on robots that walk with the blind policy. No reward is needed."""

import torch
import torch.nn.functional as F

from .config import QueryCfg
from .footholds import MapEncoder, confidence, format_estimate, next_landings, steppable_ground
from .model import CENTRE
from .robot import DEFAULT_JOINT_POS, feet_in_base, soles_from_gravity

HISTORY = 6
MAX_TIME = 50
"""Steps [0.02 s] that count as a time left of 1."""
EDGE_WEIGHT = 8.0


def imperfect_map(truth: torch.Tensor, num_y: int, num_x: int, missing: float = 0.2):
    """Heights and variances (B, P) like those of m02, from the true ones. Every map has places where it is worse, and it
    says so. A share of the maps is ``missing``: flat ground without any confidence."""
    b, device = len(truth), truth.device

    def smooth(rows, cols):
        field = torch.randn(b, 1, rows, cols, device=device)
        return F.interpolate(field, size=(num_y, num_x), mode="bilinear", align_corners=True).view(b, -1)

    # Deviations of mostly 0.5 to 5 cm, in some places up to 15 cm.
    level = torch.empty(b, 1, device=device).uniform_(-5.3, -3.5)
    deviation = torch.exp(level + 0.6 * smooth(4, 5)).clamp(0.004, 0.15)
    height = truth + deviation * (0.8 * smooth(7, 10) + 0.4 * torch.randn_like(truth))
    gone = torch.rand(b, 1, device=device) < missing
    return torch.where(gone, CENTRE, height), torch.where(gone, 0.3, deviation) ** 2


class MapPretrainer:
    def __init__(self, source, estimator, query: QueryCfg | None = None, learning_rate: float = 1e-3, iterations: int = 1000,
                 every: int = 5):
        self.source, self.estimator, self.every, self.device = source, estimator, every, source.device
        self.net = MapEncoder(query).to(self.device)
        self.optimizer = torch.optim.AdamW(self.net.parameters(), lr=learning_rate, weight_decay=1e-4)
        self.schedule = torch.optim.lr_scheduler.CosineAnnealingLR(self.optimizer, iterations, learning_rate * 0.05)
        self.history = torch.zeros(source.num_envs, HISTORY, 45, device=self.device)
        self._default = torch.tensor(DEFAULT_JOINT_POS, device=self.device)

    @torch.no_grad()
    def rollout(self, steps: int = 100) -> dict[str, torch.Tensor]:
        """Samples (N, ...) of every fifth step, with the landings that follow within the rollout."""
        mesh, points, rows = self.source.mesh, self.net.points, []
        for t in range(steps):
            d = self.source.step()
            old = self.history[:, :-1] * (~d["started"]).view(-1, 1, 1)
            self.history = torch.cat((d["obs"].unsqueeze(1), old), dim=1)
            c, s = d["yaw"].cos().view(-1, 1), d["yaw"].sin().view(-1, 1)

            def world(xy, c=c, s=s, base=d["position"]):
                x, y = xy.unbind(-1)
                return torch.stack((c * x - s * y, s * x + c * y), dim=-1) + base[:, None, :2]

            feet = feet_in_base(d["obs"][:, 9:21] + self._default)
            soles = soles_from_gravity(feet, d["obs"][:, 6:9])[..., :2]
            row = {"contact": d["state"][:, 7:11], "started": d["started"], "soles": world(soles),
                   "base": d["position"][:, :2], "c": c[:, 0], "s": s[:, 0], "command": d["obs"][:, :3]}  # fmt: skip
            if t % self.every == 0:
                at = world(points.expand(len(c), -1, -1))
                estimate = format_estimate(self.estimator(self.history.flatten(1)))
                row["state"] = torch.cat((d["obs"], estimate), dim=-1)
                row["truth"] = (mesh.height(at) - d["position"][:, 2:3]).clamp(-1.0, 0.6)
                row["steppable"] = steppable_ground(mesh.height, at)
            rows.append(row)
        full = {k: torch.stack([row[k] for row in rows]) for k in ("contact", "started", "soles", "base", "c", "s", "command")}
        when = next_landings(full["contact"], full["started"])
        picks = torch.arange(0, steps, self.every, device=self.device)
        when = when[picks]
        env = torch.arange(full["base"].shape[1], device=self.device).view(1, -1, 1)
        where = full["soles"][when.clamp_min(0), env, torch.arange(4, device=self.device)]
        move = where - full["base"][picks].unsqueeze(2)
        c, s = full["c"][picks].unsqueeze(-1), full["s"][picks].unsqueeze(-1)
        landing = torch.stack((c * move[..., 0] + s * move[..., 1], -s * move[..., 0] + c * move[..., 1]), dim=-1)
        out = {k: torch.stack([row[k] for row in rows[:: self.every]]) for k in ("state", "truth", "steppable")}
        time = (when - picks.view(-1, 1, 1)).clamp_min(0).float() / MAX_TIME
        safe = steppable_ground(mesh.height, where.flatten(0, 1)).view(when.shape)
        out |= {"landing": landing, "known": when >= 0, "time": time, "safe": safe, "command": full["command"][picks]}
        return {k: v.flatten(0, 1) for k, v in out.items()}

    def _predict(self, batch, missing: float):
        height, variance = imperfect_map(batch["truth"], self.net.num_y, self.net.num_x, missing)
        sure = confidence(variance)
        return height, sure, self.net(height, sure, batch["state"])

    def loss(self, batch, missing: float = 0.2):
        _, sure, (_, steppable, (position, deviation, time)) = self._predict(batch, missing)
        # Without a map nobody can say where the edges are.
        seen = (sure.mean(1, keepdim=True) > 0.02).float()
        step = F.binary_cross_entropy_with_logits(steppable, batch["steppable"].float(), reduction="none")
        # Only about one point in 20 is an edge. Without a weight the network calls everything steppable.
        step = torch.where(batch["steppable"], step, EDGE_WEIGHT * step)
        known = batch["known"].float()
        count = known.sum().clamp_min(1.0)
        error = (position - batch["landing"]).pow(2).sum(-1)
        # Likelihood of a round normal distribution, and the plain distance, which does not depend on the deviation.
        place = (torch.log(deviation) * 2.0 + 0.5 * error / deviation**2).clamp(max=20.0)
        parts = {
            "steppable": (step * seen).mean() / seen.mean().clamp_min(0.05),
            "landing": (known * (0.1 * place + 5.0 * (error + 1e-6).sqrt())).sum() / count,
            "time": (known * (time - batch["time"]).abs()).sum() / count,
        }
        return sum(parts.values()), parts

    def train_step(self, batch, minibatches: int = 8) -> dict[str, float]:
        total = {}
        order = torch.randperm(len(batch["state"]), device=self.device)
        for ids in order.chunk(minibatches):
            loss, parts = self.loss({k: v[ids] for k, v in batch.items()})
            self.optimizer.zero_grad(set_to_none=True)
            loss.backward()
            norm = torch.nn.utils.clip_grad_norm_(self.net.parameters(), 1.0)
            if not torch.isfinite(norm):
                raise FloatingPointError("The gradient of the map encoder is not finite.")
            self.optimizer.step()
            for k, v in parts.items():
                total[k] = total.get(k, 0.0) + v.item() * len(ids) / len(order)
        self.schedule.step()
        return total

    @torch.no_grad()
    def evaluate(self, batch) -> dict[str, float]:
        """Errors of the landing point in cm, and how well the steppable ground is found, on data not used before."""
        parts = []
        for ids in torch.arange(len(batch["state"]), device=self.device).split(4096):
            b = {k: v[ids] for k, v in batch.items()}
            height, _, (_, steppable, landing) = self._predict(b, 0.0)
            values = self.net.foot_values(height, steppable, landing)
            best = landing[0] + values[..., 5:7] * 0.15
            truth = b["steppable"].float()
            parts.append({"error": 100.0 * (landing[0] - b["landing"]).norm(dim=-1), "deviation": 100.0 * landing[1],
                          "time": (landing[2] - b["time"]).abs() * MAX_TIME * 20.0, "says": steppable > 0.0,
                          "best": self.net.look_up(truth, best)})  # fmt: skip
        out = {k: torch.cat([p[k] for p in parts]) for k in parts[0]}
        use = batch["known"] & (batch["command"].abs().sum(-1) > 0.1).unsqueeze(-1)
        result = {"landing/error cm": out["error"][use].mean().item(), "landing/time ms": out["time"][use].mean().item()}
        for name, low, high in (("0-0.1 s", 0, 5), ("0.1-0.3 s", 5, 15), ("0.3-0.6 s", 15, 30)):
            m = use & (batch["time"] * MAX_TIME >= low) & (batch["time"] * MAX_TIME < high)
            if m.any():
                result[f"landing/{name} cm"] = out["error"][m].mean().item()
        inside = out["error"] < 2.0 * out["deviation"]
        result["landing/inside 2 deviations %"] = 100.0 * inside[use].float().mean().item()
        # Guesses that need no network: the default place, and that place moved with the commanded speed.
        nominal = self.net.nominal.expand_as(batch["landing"])
        result["guess/default place cm"] = 100.0 * (nominal - batch["landing"]).norm(dim=-1)[use].mean().item()
        ahead = batch["command"][:, None, :2] * (batch["time"].unsqueeze(-1) * MAX_TIME * 0.02 + 0.12)
        result["guess/with speed cm"] = 100.0 * (nominal + ahead - batch["landing"]).norm(dim=-1)[use].mean().item()
        truth, says = batch["steppable"], out["says"]
        result["steppable/found %"] = 100.0 * says[truth].float().mean().item()
        result["steppable/edges found %"] = 100.0 * (~says)[~truth].float().mean().item()
        # How safe the steps of the blind policy are, and whether the best point near an unsafe one is safe.
        result["steps/safe %"] = 100.0 * batch["safe"][use].float().mean().item()
        unsafe = use & ~batch["safe"]
        if unsafe.any():
            result["steps/safe point near unsafe ones %"] = 100.0 * (out["best"][unsafe] > 0.5).float().mean().item()
        return result

    def save(self, path, iteration: int):
        torch.save({"model": self.net.state_dict(), "resolution": self.net.query.resolution, "iteration": iteration}, path)


def report(result: dict[str, float]) -> str:
    return "\n".join(f"  {k:42s}{v:7.1f}" for k, v in result.items())
