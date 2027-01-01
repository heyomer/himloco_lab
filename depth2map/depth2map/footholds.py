"""What the policy of p01 gets from the map: a summary of it, where the feet are going to land, and where they could.

    map 33x21 (height, confidence) -> CNN -> attention with the state of the robot as query -> 64 numbers
                                         \\-> how steppable every point is
    state of the robot 76 + summary 64 -> landing point, its deviation and the time left, for every foot

The parts are trained on the walks of the blind policy first, see ``scripts/pretrain_map_encoder.py``. The confidence is
1 for a certain map and 0 without one. It comes from the deviation of the whole map, not from the trust of m02 in the
camera: next to the legs the map is good although the camera is hardly used there.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import QueryCfg
from .estimators import query_points
from .model import CENTRE, SCALE
from .robot import DEFAULT_JOINT_POS, feet_in_base

STATE = 76
"""45 measurements of the policy and 31 outputs of the HIMLoco estimator."""
SUMMARY = 64
FOOT_VALUES = 8
CONFIDENT = 0.05
"""Deviation [m] at which the confidence has fallen to 1/e."""


def confidence(variance: torch.Tensor) -> torch.Tensor:
    return torch.exp(-variance.sqrt() / CONFIDENT)


class MapEncoder(nn.Module):
    def __init__(self, query: QueryCfg | None = None, heads: int = 4):
        super().__init__()
        self.query = query or QueryCfg()
        points = query_points(self.query, "cpu")
        self.num_x = round(self.query.length / self.query.resolution) + 1
        self.num_y = len(points) // self.num_x
        self.register_buffer("points", points, persistent=False)
        self.fine = nn.Sequential(
            nn.Conv2d(2, 16, 3, padding=1), nn.ELU(), nn.Conv2d(16, 32, 3, padding=1), nn.ELU()
        )
        self.step_head = nn.Conv2d(32, 1, 1)
        self.coarse = nn.Conv2d(32, SUMMARY - 2, 3, stride=2, padding=1)
        place = points.view(1, self.num_y, self.num_x, 2)[:, ::2, ::2].permute(0, 3, 1, 2)
        self.register_buffer("place", place.clone(), persistent=False)
        self.to_query = nn.Sequential(nn.Linear(STATE, SUMMARY), nn.ELU(), nn.Linear(SUMMARY, SUMMARY))
        self.key_value = nn.Linear(SUMMARY, 2 * SUMMARY)
        self.heads = heads
        self.out = nn.Linear(SUMMARY, SUMMARY)
        nominal = feet_in_base(torch.tensor(DEFAULT_JOINT_POS))
        self.register_buffer("nominal", nominal[:, :2].clone(), persistent=False)
        self.landing = nn.Sequential(nn.Linear(STATE + SUMMARY, 128), nn.ELU(), nn.Linear(128, 64), nn.ELU(), nn.Linear(64, 16))

    def forward(self, height: torch.Tensor, sure: torch.Tensor, state: torch.Tensor):
        """Maps (B, P) in the order of the height scan, and the state (B, 76). Returns the summary (B, 64), the logit
        that a point is steppable (B, P), and the landing: position (B, 4, 2), deviation (B, 4) and time left (B, 4)."""
        b = len(height)
        image = torch.stack(((height - CENTRE) / SCALE, sure), dim=1).view(b, 2, self.num_y, self.num_x)
        fine = self.fine(image)
        steppable = self.step_head(fine).flatten(1)
        cells = torch.cat((F.elu(self.coarse(fine)), self.place.expand(b, -1, -1, -1)), dim=1).flatten(2).transpose(1, 2)

        def split(x):
            return x.view(b, -1, self.heads, SUMMARY // self.heads).transpose(1, 2)

        key, value = self.key_value(cells).chunk(2, dim=-1)
        found = F.scaled_dot_product_attention(split(self.to_query(state)), split(key), split(value))
        summary = F.elu(self.out(found.transpose(1, 2).reshape(b, SUMMARY)))
        raw = self.landing(torch.cat((state, summary), dim=-1)).view(b, 4, 4)
        position = self.nominal + 0.4 * torch.tanh(raw[..., :2])
        # Between 1 and 30 cm.
        deviation = 0.01 * torch.exp(3.4 * torch.sigmoid(raw[..., 2]))
        return summary, steppable, (position, deviation, torch.sigmoid(raw[..., 3]))

    def look_up(self, grid: torch.Tensor, xy: torch.Tensor) -> torch.Tensor:
        """Values (B, N) of maps (B, P) at points (B, N, 2) of the heading frame."""
        q = self.query
        where = torch.stack((xy[..., 0] / (q.length / 2), xy[..., 1] / (q.width / 2)), dim=-1).unsqueeze(1)
        image = grid.view(-1, 1, self.num_y, self.num_x)
        return F.grid_sample(image, where, align_corners=True, padding_mode="border").flatten(1)

    def foot_surroundings(self, height: torch.Tensor, soles: torch.Tensor, spacing: float = 0.05) -> torch.Tensor:
        """Ground (B, 4, 9) around the soles (B, 4, 3) in the heading frame, relative to the sole, as START gives it to
        its policy. Read from the map, so nothing has to be learned."""
        side = torch.tensor((-spacing, 0.0, spacing), device=soles.device)
        around = torch.stack(torch.meshgrid(side, side, indexing="ij"), dim=-1).view(1, 1, 9, 2)
        ground = self.look_up(height, (soles[..., None, :2] + around).flatten(1, 2)).view(-1, 4, 9)
        return ((ground - soles[..., 2:]) / SCALE).clamp(-2.0, 2.0)

    @torch.no_grad()
    def foot_values(self, height, steppable, landing, reach: float = 0.15, cost: float = 0.3) -> torch.Tensor:
        """The 8 numbers of every foot (B, 4, 8) for the policy: landing point relative to the default place of the foot,
        its deviation, the time left, how steppable the ground is there, and direction and height of the best point
        within ``reach``. ``cost`` is what the full distance takes off a chance between 0 and 1."""
        position, deviation, time = landing
        chance = torch.sigmoid(steppable)
        distance = torch.cdist(position, self.points.expand(len(position), -1, -1))
        score = torch.where(distance <= reach, chance.unsqueeze(1) - cost * distance / reach, -10.0)
        best = score.argmax(-1)
        move = self.points[best] - position
        # A landing point outside of the map has no point in reach.
        inside = score.gather(-1, best.unsqueeze(-1)) > -5.0
        level = height.gather(1, best).unsqueeze(-1)
        return torch.cat(
            (
                (position - self.nominal) * 5.0,
                deviation.unsqueeze(-1) * 10.0,
                time.unsqueeze(-1),
                self.look_up(chance, position).unsqueeze(-1),
                torch.where(inside, move / reach, 0.0),
                torch.where(inside, (level - CENTRE) / SCALE, 0.0),
            ),
            dim=-1,
        )


HOLE_DEPTH = 0.45
"""Ground this far below that on both sides is the floor of a hole. Two steps of a staircase stay below it."""


def _in_hole(height_at, xy: torch.Tensor, here: torch.Tensor, reach: float = 0.48, spacing: float = 0.08) -> torch.Tensor:
    """Whether world points (M, 2) with the height ``here`` lie in a hole: along one of four lines through the point the
    ground is much higher on both sides within ``reach``. Stairs and the rim of a pit are higher on one side only."""
    angle = torch.arange(8, device=xy.device) * (torch.pi / 4)
    out = torch.arange(1, round(reach / spacing) + 1, device=xy.device) * spacing
    rays = out.view(1, -1, 1) * torch.stack((angle.cos(), angle.sin()), dim=-1).unsqueeze(1)
    high = (height_at(xy.view(-1, 1, 1, 2) + rays) > here.view(-1, 1, 1) + HOLE_DEPTH).any(-1)
    return (high[:, :4] & high[:, 4:]).any(-1)


def steppable_ground(height_at, xy: torch.Tensor, margin: float = 0.04, step: float = 0.03, whole_map: bool = False):
    """Whether the small round foot of the Go2 stands safely at world points (B, N, 2): the ground ``margin`` away differs
    by less than ``step`` in all directions, and the point is not on the floor of a hole. This rules out edges, and slopes
    above about 37 degrees. With ``whole_map`` the N points are those of a map that shows the surroundings of a hole, so
    only points far below the highest one have to be looked at again."""
    angle = torch.arange(8, device=xy.device) * (torch.pi / 4)
    around = xy.unsqueeze(-2) + margin * torch.stack((angle.cos(), angle.sin()), dim=-1)
    here = height_at(xy)
    good = ((height_at(around) - here.unsqueeze(-1)).abs() < step).all(-1)
    check = good & (here < here.amax(-1, keepdim=True) - HOLE_DEPTH) if whole_map else good.clone()
    if check.any():
        good[check] = ~_in_hole(height_at, xy[check], here[check])
    return good


def next_landings(contact: torch.Tensor, started: torch.Tensor, min_air: int = 3) -> torch.Tensor:
    """Step (T, B, 4) at which every foot lands next, from contacts (T, B, 4), or -1. A landing follows at least
    ``min_air`` steps in the air. Nothing is known across a reset or after the end of the recording."""
    steps, touching = len(contact), contact > 0.5
    air = torch.zeros_like(contact[0], dtype=torch.long)
    landed = torch.zeros_like(touching)
    for t in range(steps):
        air = torch.where(started[t].unsqueeze(-1), 0, air)
        landed[t] = touching[t] & (air >= min_air)
        air = torch.where(touching[t], 0, air + 1)
    out = torch.full(contact.shape, -1, dtype=torch.long, device=contact.device)
    after = torch.full_like(air, -1)
    for t in range(steps - 1, -1, -1):
        out[t] = after
        after = torch.where(landed[t], t, after)
        after = torch.where(started[t].unsqueeze(-1), -1, after)
    return out


def landing_labels(contact, started, soles, base, cos, sin):
    """Where and when every foot lands next, for all steps of a recording. ``contact`` (T, B, 4), ``started`` (T, B),
    soles (T, B, 4, 2) and base (T, B, 2) in the world, and cosine and sine (T, B) of the heading. Returns the landing point
    (T, B, 4, 2) in the heading frame of the step itself, the steps left (T, B, 4), and which of them are known."""
    when = next_landings(contact, started)
    b, device = contact.shape[1], contact.device
    where = soles[when.clamp_min(0), torch.arange(b, device=device).view(1, -1, 1), torch.arange(4, device=device)]
    move = where - base.unsqueeze(2)
    c, s = cos.unsqueeze(-1), sin.unsqueeze(-1)
    landing = torch.stack((c * move[..., 0] + s * move[..., 1], -s * move[..., 0] + c * move[..., 1]), dim=-1)
    left = (when - torch.arange(len(when), device=device).view(-1, 1, 1)).clamp_min(0)
    return landing, left, when >= 0


def edge_distance(height_at, xy: torch.Tensor, radii=(0.025, 0.05, 0.075, 0.1), step: float = 0.04) -> torch.Tensor:
    """Smallest of the ``radii`` at which the ground around world points (B, N, 2) lies ``step`` higher or lower, and one
    more than the largest radius where it does not."""
    angle = torch.arange(8, device=xy.device) * (torch.pi / 4)
    ring = torch.stack((angle.cos(), angle.sin()), dim=-1)
    here, out = height_at(xy).unsqueeze(-1), torch.full(xy.shape[:-1], radii[-1] + 0.025, device=xy.device)
    for r in reversed(radii):
        near = ((height_at(xy.unsqueeze(-2) + r * ring) - here).abs() > step).any(-1)
        out = torch.where(near, r, out)
    return out


def steppable_cells(height: torch.Tensor, num_y: int, num_x: int, step: float = 0.035) -> torch.Tensor:
    """The rules of ``steppable_ground`` on the cells of a map (B, P) itself: every neighbour, 5 cm away, is about level, and
    the cell is not in a hole of up to 40 cm. A hole at the border of the map, whose other side is not in it, is missed."""
    image = height.view(-1, 1, num_y, num_x)
    padded = F.pad(image, (1, 1, 1, 1), mode="replicate")
    high, low = F.max_pool2d(padded, 3, stride=1), -F.max_pool2d(-padded, 3, stride=1)
    # Morphological closing: fills everything that is narrower than the window.
    filled = -F.max_pool2d(-F.max_pool2d(image, 9, stride=1, padding=4), 9, stride=1, padding=4)
    return ((high - image < step) & (image - low < step) & (filled - image < HOLE_DEPTH)).flatten(1)


def load_estimator(path, device: str) -> nn.Module:
    """The encoder of HIMLoco from a checkpoint (model_*.pt) or from an exported policy.pt."""
    try:
        weights = torch.load(path, map_location=device, weights_only=True)["model_state_dict"]
    except RuntimeError:  # an exported policy is a program, not only weights
        weights = torch.jit.load(str(path), map_location=device).state_dict()
    names = {k: k.removeprefix("estimator.").removeprefix("encoder.") for k in weights if k.startswith("estimator.")}
    encoder = {name: weights[k] for k, name in names.items() if name[0].isdigit()}
    layers = sorted({int(k.split(".")[0]) for k in encoder})
    net = []
    for i in layers:
        size = encoder[f"{i}.weight"].shape
        net += [nn.Linear(size[1], size[0]), nn.ELU()]
    net = nn.Sequential(*net[:-1])
    net.load_state_dict(encoder)
    return net.to(device).eval().requires_grad_(False)


def format_estimate(raw: torch.Tensor) -> torch.Tensor:
    """What the policy of HIMLoco gets, see ``format_encoder_output`` in him_estimator.py."""
    return torch.cat((raw[..., :7], torch.sigmoid(raw[..., 7:11]), raw[..., 11:15], F.normalize(raw[..., 15:], dim=-1)), -1)
