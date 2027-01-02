"""Two terrain estimators and a network that decides which of them to trust (m02).

    camera estimator   depth image (as the grid of m01) and body motion   -> the surface that the camera sees
    blind estimator    joints, IMU, last action and command               -> the ground that the feet feel, motion, contacts
    selector           both maps, the feet and the age of the image       -> trust in the camera for every point

The camera estimator never gets the feet and the blind one never gets the camera. When they disagree, this is therefore
visible. A foot that goes below the surface the camera saw, without contact, is such a disagreement: it shows up while
the foot is still in the air. The selector is trained with the likelihood of the true ground under a mixture of both
maps, so nobody has to tell it when the camera is wrong. Rate: that of the policy, 50 Hz. Images may come at any time.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import GridCfg, QueryCfg
from .grid_memory import GridMemory, body_motion
from .model import CENTRE, SCALE
from .robot import DEFAULT_JOINT_POS, feet_in_base, soles_from_gravity, velocity_from_feet

NUM_OBS = 45
"""Command 3, angular velocity 3 (x 0.25), gravity 3, joint angles 12, joint speeds 12 (x 0.05), last action 12."""
NUM_STATE = 15
"""Base velocity 3 (x 2), then height (x 10), contact and vertical speed of the four feet, as in the h01 estimator."""
MIN_DEVIATION = 0.01


def query_points(query: QueryCfg, device) -> torch.Tensor:
    """Points (P, 2) of the heading frame, in the order of the height scan of Isaac Lab: x runs fastest."""
    x = torch.arange(round(query.length / query.resolution) + 1, device=device) * query.resolution - query.length / 2
    y = torch.arange(round(query.width / query.resolution) + 1, device=device) * query.resolution - query.width / 2
    gy, gx = torch.meshgrid(y, x, indexing="ij")
    return torch.stack((gx, gy), dim=-1).view(-1, 2)


def _log_variance(raw: torch.Tensor) -> torch.Tensor:
    """In m^2, between (5 mm)^2 and (0.6 m)^2."""
    return -5.8 + 4.8 * torch.tanh(raw / 4.0)


def _unroll(cell: nn.GRUCell, x: torch.Tensor, hidden: torch.Tensor, started: torch.Tensor):
    """Run a GRU over (T, B, C). ``started`` (T, B) clears the memory before the step."""
    out = []
    for value, start in zip(x, started):
        hidden = cell(value, hidden * (~start).unsqueeze(1))
        out.append(hidden)
    return torch.stack(out), hidden


def _mlp(a: int, b: int, c: int) -> nn.Sequential:
    return nn.Sequential(nn.Linear(a, b), nn.ELU(), nn.Linear(b, c))


class TerrainEstimator(nn.Module):
    def __init__(self, query: QueryCfg | None = None, grid: GridCfg | None = None, hidden: int = 256,
                 selector_hidden: int = 128, grid_memory: bool = False):
        """With ``grid_memory`` the camera estimator remembers a grid on the ground (``grid_memory.py``) and not a vector."""
        super().__init__()
        self.grid_memory = grid_memory
        self.query = query or QueryCfg()
        self.hidden, self.selector_hidden, self.features = hidden, selector_hidden, 128
        self.register_buffer("points", query_points(self.query, "cpu"), persistent=False)
        self.register_buffer("default_joint_pos", torch.tensor(DEFAULT_JOINT_POS), persistent=False)
        p = len(self.points)
        self.num_x = round(self.query.length / self.query.resolution) + 1
        self.num_y = p // self.num_x

        self.blind_in = nn.Sequential(nn.Linear(NUM_OBS, 128), nn.ELU())
        self.blind_gru = nn.GRUCell(128, hidden)
        self.blind_map = _mlp(hidden, 256, 2 * p)
        self.blind_state = _mlp(hidden, 64, NUM_STATE)

        def conv(a, b):
            return nn.Sequential(nn.Conv2d(a, b, 3, stride=2, padding=1), nn.GroupNorm(4, b), nn.SiLU())

        grid = grid or GridCfg()
        if grid_memory:
            self.camera_grid = GridMemory(grid)
        else:
            size = 32 * (grid.size_x // 8) * (grid.size_y // 8)
            self.camera_in = nn.Sequential(
                conv(3, 16), conv(16, 32), conv(32, 32), nn.Flatten(), nn.Linear(size, self.features), nn.ELU()
            )
            # Motion 9, whether an image has arrived, and the age of the last one.
            self.camera_gru = nn.GRUCell(self.features + 11, hidden)
            self.camera_map = _mlp(hidden, 256, 2 * p)

        # Per foot: position 3, contact, speed, distance to both maps, and the deviation of the maps there.
        self.selector_in = nn.Sequential(nn.Linear(4 * 9 + 11, 128), nn.ELU())
        self.selector_gru = nn.GRUCell(128, selector_hidden)
        self.selector_all = nn.Linear(selector_hidden, p)
        self.selector_cell = _mlp(3, 16, 1)
        camera = () if grid_memory else (self.camera_map[-1],)
        for layer in (self.blind_map[-1], *camera, self.selector_all, self.selector_cell[-1]):
            nn.init.normal_(layer.weight, std=1e-3)
            nn.init.zeros_(layer.bias)

    def start(self, num_envs: int, device) -> tuple[torch.Tensor, ...]:
        vectors = tuple(torch.zeros(num_envs, n, device=device) for n in (self.hidden, self.selector_hidden, 1))
        if self.grid_memory:
            # Joint angles 12, turning rate 3 and contacts 4 of the last step, for the motion over the grid.
            camera = (torch.zeros(num_envs, 19, device=device), *self.camera_grid.start(num_envs, device))
        else:
            camera = (vectors[0].clone(),)
        return vectors + camera

    def _walked(self, obs, started, state, last):
        """Velocity (T, B, 3) of the base from the legs and the gyroscope, and what the next call needs as ``last``. The blind
        estimator only says which feet stand, and fills in while none does: its own velocity has a small constant error, which
        moves the holes in the grid."""
        now = torch.cat((obs[..., 9:21] + self.default_joint_pos, obs[..., 3:6] / 0.25, torch.sigmoid(state[..., 7:11])), -1)
        before = torch.cat((last.unsqueeze(0), now[:-1]))
        before = torch.where(started.unsqueeze(-1), now, before)
        joints, turning, contact = now.split((12, 3, 4), dim=-1)
        guess = state[..., :3] / 2.0
        before = before.split((12, 3, 4), dim=-1)
        return velocity_from_feet(joints, turning, obs[..., 6:9], contact, guess, *before), now[-1]

    def _read(self, grid: torch.Tensor, xy: torch.Tensor) -> torch.Tensor:
        """Values (N, 4) of maps (N, P) at points (N, 4, 2) of the heading frame."""
        q = self.query
        where = torch.stack((xy[..., 0] / (q.length / 2), xy[..., 1] / (q.width / 2)), dim=-1).unsqueeze(1)
        image = grid.view(-1, 1, self.num_y, self.num_x)
        return F.grid_sample(image, where, align_corners=True, padding_mode="border").view(-1, 4)

    def forward(self, obs: torch.Tensor, started: torch.Tensor, images: torch.Tensor, step: torch.Tensor,
                env: torch.Tensor, memory: tuple[torch.Tensor, ...], delay: torch.Tensor | None = None):
        """Sequences (T, B, ...). ``images`` (K, 3, X, Y) are the maps of m01, from ``prepare_images``, and arrive at
        time ``step`` (K,) for robot ``env`` (K,), ``delay`` (K,) steps after they were taken. Only the grid memory needs the
        delay. Returns the outputs and the memory after the last step."""
        t, b = obs.shape[:2]
        blind_memory, selector_memory, age, *camera_memory = memory

        h, blind_memory = _unroll(self.blind_gru, self.blind_in(obs), blind_memory, started)
        blind, blind_raw = self.blind_map(h).chunk(2, dim=-1)
        blind = blind * SCALE + CENTRE
        blind_log_variance = _log_variance(blind_raw)
        state = self.blind_state(h)

        new = torch.zeros(t, b, 1, device=obs.device)
        features = torch.zeros(t, b, self.features, device=obs.device)
        if len(images):
            new[step, env] = 1.0
        if len(images) and not self.grid_memory:
            features = features.index_put((step, env), self.camera_in(images).to(features.dtype))
        ages = []
        for fresh, start in zip(new.unbind(0), started):
            age = torch.where(start.unsqueeze(1), 1.0, (age + 0.02).clamp(max=1.0)) * (1.0 - fresh)
            ages.append(age)
        ages = torch.stack(ages)
        motion = torch.cat((state[..., :3].detach(), obs[..., 3:9]), dim=-1)
        signal = torch.cat((motion, new, ages), dim=-1)
        if self.grid_memory:
            last, *grid_memory = camera_memory
            velocity, last = self._walked(obs, started, state.detach(), last)
            moves = body_motion(velocity, obs[..., 3:6] / 0.25, obs[..., 6:9])
            if delay is None:
                raise ValueError("The grid memory has to know how old every image is.")
            camera, camera_log_variance, grid_memory = self.camera_grid(
                images, step, env, delay, moves, motion, started, grid_memory, self.points
            )
            camera_memory = (last, *grid_memory)
            camera = camera.clamp(-1.0, 0.6)
        else:
            velocity = motion[..., :3] / 2.0
            h, last = _unroll(self.camera_gru, torch.cat((features, signal), -1), camera_memory[0], started)
            camera_memory = (last,)
            camera, camera_raw = self.camera_map(h).chunk(2, dim=-1)
            camera = camera * SCALE + CENTRE
            camera_log_variance = _log_variance(camera_raw)

        # From here on nothing flows back: the selector may not bend the two estimators to its needs.
        maps = [m.detach() for m in (camera, camera_log_variance, blind, blind_log_variance)]
        feet = feet_in_base(obs[..., 9:21] + self.default_joint_pos)
        soles = soles_from_gravity(feet, obs[..., 6:9]).flatten(0, 1)
        at_feet = [self._read(m.flatten(0, 1), soles[..., :2]) for m in maps]
        contact, speed = torch.sigmoid(state[..., 7:11]).detach().flatten(0, 1), state[..., 11:15].detach().flatten(0, 1)
        z = soles[..., 2]
        camera_gap, blind_gap = z - at_feet[0], z - at_feet[2]
        x = torch.cat(
            (
                soles.flatten(1),
                contact,
                speed,
                (camera_gap * 10.0).clamp(-3.0, 3.0),
                (blind_gap * 10.0).clamp(-3.0, 3.0),
                at_feet[1] / 4.0 + 1.5,
                at_feet[3] / 4.0 + 1.5,
                signal.flatten(0, 1),
            ),
            dim=-1,
        ).view(t, b, -1)
        h, selector_memory = _unroll(self.selector_gru, self.selector_in(x), selector_memory, started)
        cell = torch.stack(((maps[0] - maps[2]) * 5.0, maps[1] / 4.0 + 1.5, maps[3] / 4.0 + 1.5), dim=-1)
        trust = self.selector_all(h) + self.selector_cell(cell).squeeze(-1)

        gate = torch.sigmoid(trust)
        height = gate * maps[0] + (1.0 - gate) * maps[2]
        variance = (
            gate * (maps[1].exp() + (maps[0] - height) ** 2) + (1.0 - gate) * (maps[3].exp() + (maps[2] - height) ** 2)
        )
        out = {
            "height": height, "variance": variance, "trust": gate, "trust_logit": trust, "state": state,
            "velocity": velocity,
            "camera": camera, "camera_log_variance": camera_log_variance,
            "blind": blind, "blind_log_variance": blind_log_variance,
        }  # fmt: skip
        return out, (blind_memory, selector_memory, age, *camera_memory)


class MapSharpener(nn.Module):
    """Small U-Net behind the selector, as the second stage of START (arXiv 2512.13153). The estimators draw their maps from
    one vector, which blurs the steps. This network sees them as images. It gets both maps, so it can also use what the
    selected one has lost. Its output is a correction, which starts at zero."""

    def __init__(self, query: QueryCfg | None = None):
        super().__init__()
        q = query or QueryCfg()
        self.num_x = round(q.length / q.resolution) + 1
        self.num_y = round(q.width / q.resolution) + 1

        def block(a, b, stride=1):
            return nn.Sequential(
                nn.Conv2d(a, b, 3, stride=stride, padding=1), nn.GroupNorm(4, b), nn.SiLU(),
                nn.Conv2d(b, b, 3, padding=1), nn.GroupNorm(4, b), nn.SiLU(),
            )  # fmt: skip

        self.down1, self.down2, self.down3 = block(6, 16), block(16, 32, 2), block(32, 48, 2)
        self.up2, self.up1 = block(48 + 32, 32), block(32 + 16, 16)
        self.out = nn.Conv2d(16, 2, 1)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)

    def forward(self, out: dict) -> tuple[torch.Tensor, torch.Tensor]:
        """Height and log variance (N, P) from the outputs (N, P) of ``TerrainEstimator``."""
        log_variance = torch.log(out["variance"] + 1e-6)
        x = torch.stack(
            (
                *((out[k] - CENTRE) / SCALE for k in ("height", "camera", "blind")),
                log_variance / 4.0 + 1.5,
                out["camera_log_variance"] / 4.0 + 1.5,
                out["trust"],
            ),
            dim=1,
        ).view(-1, 6, self.num_y, self.num_x)
        a = self.down1(x)
        b = self.down2(a)
        c = self.down3(b)
        b = self.up2(torch.cat((F.interpolate(c, size=b.shape[-2:], mode="nearest"), b), dim=1))
        a = self.up1(torch.cat((F.interpolate(b, size=a.shape[-2:], mode="nearest"), a), dim=1))
        change, wider = self.out(a).flatten(2).unbind(1)
        return out["height"] + SCALE * change, (log_variance + wider).clamp(-10.6, -1.0)


def sharp_loss(height: torch.Tensor, log_variance: torch.Tensor, ground: torch.Tensor) -> torch.Tensor:
    """L1 for the height, as in START, and the likelihood of the error for the variance alone."""
    error = (height - ground).abs()
    return 10.0 * error.mean() + 0.05 * (log_variance + error.detach() ** 2 / log_variance.exp()).mean()


@torch.no_grad()
def prepare_images(net, grids: torch.Tensor) -> torch.Tensor:
    """Completed height, deviation and measured cells (K, 3, X, Y) of local grids, from the trained network of m01."""
    if not len(grids):
        return grids.new_zeros(0, 3, *grids.shape[1:])
    height, log_variance = net(grids)
    return torch.stack(((height - CENTRE) / SCALE, log_variance / 4.0 + 1.5, (grids > net.empty).float()), dim=1)


def _map_loss(height, log_variance, truth, beta: float = 0.5):
    variance = log_variance.exp()
    loss = 0.5 * (log_variance + (truth - height) ** 2 / variance)
    return (variance.detach() ** beta * loss).mean() * 10.0


def drift(estimate: torch.Tensor, velocity: torch.Tensor, started: torch.Tensor, steps: int = 25, dt: float = 0.02):
    """How far the robot is from where the estimated velocity (T, B, 3) says after ``steps`` steps [m], (N, B, 3), and which
    of these windows are without a restart."""
    n = len(estimate) // steps
    way = ((estimate - velocity) * dt)[: n * steps].unflatten(0, (n, steps)).sum(1)
    return way, ~started[: n * steps].unflatten(0, (n, steps)).any(1)


def estimator_loss(out: dict, ground, seen, state, weight: torch.Tensor | None = None, started: torch.Tensor | None = None):
    """``ground`` and ``seen`` (T, B, P): heights of the real ground and of the surface that the camera sees.
    ``weight`` (T, B) says how much a step counts for the selector."""
    s = out["state"]
    losses = {
        "blind map": _map_loss(out["blind"], out["blind_log_variance"], ground),
        "camera map": _map_loss(out["camera"], out["camera_log_variance"], seen),
        "state": F.mse_loss(s[..., :7], state[..., :7])
        + F.mse_loss(s[..., 11:], state[..., 11:])
        + F.binary_cross_entropy_with_logits(s[..., 7:11], state[..., 7:11]),
    }

    if started is not None:
        # The grid memory lives from the position, in which a small constant error of the velocity adds up. Falls do not
        # count more than 10 cm.
        way, whole = drift(s[..., :3] / 2.0, state[..., :3] / 2.0, started)
        size = F.huber_loss(way / 0.1, torch.zeros_like(way), reduction="none", delta=0.5).mean(-1)
        losses["drift"] = 2.0 * (size * whole).sum() / whole.sum().clamp_min(1)

    def log_likelihood(name):
        log_variance = torch.log(out[name + "_log_variance"].detach().exp() + MIN_DEVIATION**2)
        return -0.5 * (log_variance + (ground - out[name].detach()) ** 2 / log_variance.exp())

    trust = out["trust_logit"]
    both = torch.stack((F.logsigmoid(trust) + log_likelihood("camera"), F.logsigmoid(-trust) + log_likelihood("blind")))
    likelihood = torch.logsumexp(both, dim=0).mean(-1)
    losses["selector"] = -0.2 * (likelihood.mean() if weight is None else (weight * likelihood).sum() / weight.sum())
    return sum(losses.values()), losses
