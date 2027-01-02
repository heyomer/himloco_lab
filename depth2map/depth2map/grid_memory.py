"""Memory of the camera as a grid on the ground, instead of one vector.

The vector memory of m02 has to learn how every hole wanders through it while the robot walks. Here the grid stays where it
is and the robot moves over it, so edges do not blur. Where the robot is follows from the feet that stand, and from the turning
rate of the IMU (``velocity_from_feet`` in ``robot.py``). Its drift does not matter much, because the robot steps on a place
about one second after it has seen it. No other odometry is needed. A small convolutional GRU decides for every cell what to take
from a new image, as the fixed rules of AME-2 do in ``fusion.py``.
"""

import torch
import torch.nn as nn

from .config import GridCfg
from .geometry import cell_centres
from .model import CENTRE, SCALE

CHANNELS = 16
RECENT = 6
"""Poses that are kept to find out where an image was taken that arrives up to 5 steps later."""
UNKNOWN = -2.2
"""Log variance of a cell that was never seen, about (33 cm)^2."""


def heading_axes(gravity: torch.Tensor) -> torch.Tensor:
    """Rotation (..., 3, 3) whose columns are x, y and z of the heading frame in the base frame."""
    up = -gravity / gravity.norm(dim=-1, keepdim=True).clamp_min(1e-6)
    forward = torch.zeros_like(up)
    forward[..., 0] = 1.0
    x = forward - up[..., :1] * up
    x = x / x.norm(dim=-1, keepdim=True).clamp_min(1e-6)
    return torch.stack((x, torch.linalg.cross(up, x), up), dim=-1)


def body_motion(velocity: torch.Tensor, turning: torch.Tensor, gravity: torch.Tensor, dt: float = 0.02) -> torch.Tensor:
    """Step (..., 4) of x, y, z and yaw in the heading frame, from velocities (..., 3) in the base frame."""
    axes = heading_axes(gravity)
    step = (velocity.unsqueeze(-2) @ axes).squeeze(-2)
    yaw = (turning.unsqueeze(-2) @ axes).squeeze(-2)[..., 2:]
    return torch.cat((step, yaw), dim=-1) * dt


def compose(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Pose b, given in the frame of pose a, in the frame of a's reference. Poses are (..., 4): x, y, z, yaw."""
    c, s = a[..., 3].cos(), a[..., 3].sin()
    x, y = a[..., 0] + c * b[..., 0] - s * b[..., 1], a[..., 1] + s * b[..., 0] + c * b[..., 1]
    return torch.stack((x, y, a[..., 2] + b[..., 2], a[..., 3] + b[..., 3]), dim=-1)


class GridMemory(nn.Module):
    def __init__(self, grid: GridCfg, resolution: float = 0.05, reach: float = 1.6):
        super().__init__()
        self.grid, self.resolution, self.half = grid, resolution, round(reach / resolution)
        self.size = 2 * self.half + 1
        steps = torch.arange(-self.half, self.half + 1) * resolution
        self.register_buffer("cells", torch.stack(torch.meshgrid(steps, steps, indexing="ij"), dim=-1), persistent=False)
        self.register_buffer("places", cell_centres(grid, "cpu").flatten(0, 1), persistent=False)
        c, whole = CHANNELS, 4
        # What the whole image looks like, to notice a camera that fails.
        self.see = nn.Sequential(
            nn.Conv2d(3, 8, 3, stride=2, padding=1), nn.SiLU(), nn.Conv2d(8, 16, 3, stride=2, padding=1), nn.SiLU()
        )
        self.judge = nn.Sequential(nn.Linear(16 + 9, 32), nn.SiLU(), nn.Linear(32, whole))
        inputs = 3 + 2 + whole  # the image, height and deviation in the memory, the whole image
        self.gates = nn.Conv2d(inputs + c, 2 * c, 5, padding=2)
        self.change = nn.Conv2d(inputs + c, c, 5, padding=2)
        self.out = nn.Sequential(nn.Conv2d(c + inputs, 32, 3, padding=1), nn.SiLU(), nn.Conv2d(32, 3, 3, padding=1))
        nn.init.normal_(self.out[-1].weight, std=1e-3)
        nn.init.zeros_(self.out[-1].bias)

    def start(self, n: int, device) -> tuple[torch.Tensor, ...]:
        """Grid (height above the start, log variance, features), its middle, and the last poses of the robot on it."""
        known = torch.zeros(n, CHANNELS + 2, self.size, self.size, device=device)
        known[:, 0], known[:, 1] = CENTRE, UNKNOWN
        return known, torch.zeros(n, 2, device=device), torch.zeros(n, RECENT, 4, device=device)

    def _look_up(self, known: torch.Tensor, xy: torch.Tensor):
        """Nearest cells (B, C, N) of points (B, N, 2) relative to the middle, and whether they are inside."""
        cell = torch.round(xy / self.resolution).long() + self.half
        inside = ((cell >= 0) & (cell < self.size)).all(-1)
        cell = cell.clamp(0, self.size - 1)
        index = (cell[..., 0] * self.size + cell[..., 1]).unsqueeze(1).expand(-1, known.shape[1], -1)
        return known.flatten(2).gather(2, index), inside

    def _centred(self, known: torch.Tensor, middle: torch.Tensor, place: torch.Tensor, z: torch.Tensor):
        """Move the grid by whole cells, so that the robot is close to its middle again. New cells are flat ground
        below the base height ``z`` (B,)."""
        new = torch.round(place / self.resolution) * self.resolution
        out, inside = self._look_up(known, (self.cells.flatten(0, 1) + (new - middle).unsqueeze(1)))
        empty = torch.zeros_like(out)
        empty[:, 0], empty[:, 1] = CENTRE + z.unsqueeze(1), UNKNOWN
        return torch.where(inside.unsqueeze(1), out, empty).view_as(known), new

    def update(self, known, middle, pose, image, motion) -> torch.Tensor:
        """Put images (B, 3, X, Y) of ``prepare_images``, taken at poses (B, 4), into the grids. The network works in the
        frame of the image, where holes always come from the front. What it says is then applied to the cells of the grid,
        so what stays in the grid is never moved."""
        g, b = self.grid, len(image)
        z = pose[:, 2].view(b, 1, 1, 1)
        c, s = pose[:, 3:].cos(), pose[:, 3:].sin()
        x, y = self.places.unbind(-1)
        there = torch.stack((c * x - s * y, s * x + c * y), dim=-1) + (pose[:, :2] - middle).unsqueeze(1)
        old = self._look_up(known, there)[0].view(b, -1, g.size_x, g.size_y)
        whole = self.judge(torch.cat((self.see(image).mean((2, 3)), motion), dim=-1)).view(b, -1, 1, 1)
        height, hidden = ((old[:, :1] - z - CENTRE) / SCALE).clamp(-4.0, 4.0), old[:, 2:]
        x = torch.cat((image, height, old[:, 1:2] / 4.0 + 1.5, whole.expand(-1, -1, g.size_x, g.size_y)), dim=1)
        reset, keep = torch.sigmoid(self.gates(torch.cat((x, hidden), dim=1))).chunk(2, dim=1)
        new = torch.tanh(self.change(torch.cat((x, reset * hidden), dim=1)))
        say = self.out(torch.cat((keep * hidden + (1.0 - keep) * new, x), dim=1))

        # Every cell of the grid takes the nearest cell of the image, if it lies in it.
        offset = self.cells.flatten(0, 1) + (middle - pose[:, :2]).unsqueeze(1)
        ix = torch.floor((c * offset[..., 0] + s * offset[..., 1] - g.x_min) / g.resolution).long()
        iy = torch.floor((-s * offset[..., 0] + c * offset[..., 1] - g.y_min) / g.resolution).long()
        inside = ((ix >= 0) & (ix < g.size_x) & (iy >= 0) & (iy < g.size_y)).view(b, 1, self.size, self.size)
        index = ix.clamp(0, g.size_x - 1) * g.size_y + iy.clamp(0, g.size_y - 1)
        said = torch.cat((image[:, :2], say, keep, new), dim=1).flatten(2)
        said = said.gather(2, index.unsqueeze(1).expand(-1, said.shape[1], -1)).view(b, -1, self.size, self.size)
        seen, log_seen, take, correct, unsure = said[:, :5].split(1, dim=1)
        keep, new = said[:, 5:].chunk(2, dim=1)
        # It starts as a filter that weighs both heights by their deviations.
        log_seen = (log_seen - 1.5) * 4.0
        take = torch.sigmoid(known[:, 1:2] - log_seen + 5.0 * take)
        height = take * (seen * SCALE + CENTRE + z) + (1.0 - take) * known[:, :1] + correct * SCALE
        certain = (take * log_seen + (1.0 - take) * known[:, 1:2] + 5.0 * unsure).clamp(-10.6, -1.0)
        return torch.where(inside, torch.cat((height, certain, keep * known[:, 2:] + (1.0 - keep) * new), dim=1), known)

    def read(self, known, middle, pose, points):
        """Height relative to the base and log variance (B, P) at points (P, 2) of the heading frame of poses (B, 4)."""
        c, s = pose[:, 3:].cos(), pose[:, 3:].sin()
        xy = torch.stack((c * points[:, 0] - s * points[:, 1], s * points[:, 0] + c * points[:, 1]), dim=-1)
        out, inside = self._look_up(known[:, :2], xy + (pose[:, :2] - middle).unsqueeze(1))
        return torch.where(inside, out[:, 0] - pose[:, 2:3], CENTRE), torch.where(inside, out[:, 1], UNKNOWN)

    def forward(self, images, step, env, delay, moves, motion, started, memory, points):
        """Sequences (T, B, ...) as in ``TerrainEstimator``. ``delay`` (K,) is the number of steps since the image was
        taken, ``moves`` (T, B, 4) the steps of ``body_motion`` and ``motion`` (T, B, 9) what the camera may know of it."""
        known, middle, poses = memory
        empty, heights, variances = self.start(1, known.device)[0], [], []
        for t in range(len(moves)):
            reset = started[t]
            if reset.any():
                known = torch.where(reset.view(-1, 1, 1, 1), empty, known)
                middle = torch.where(reset.unsqueeze(-1), 0.0, middle)
                poses = torch.where(reset.view(-1, 1, 1), 0.0, poses)
            now = compose(poses[:, 0], torch.where(reset.unsqueeze(-1), 0.0, moves[t]))
            poses = torch.cat((now.unsqueeze(1), poses[:, :-1]), dim=1)
            at = (step == t).nonzero().squeeze(1)
            if len(at):
                ids = env[at]
                taken = poses[ids, delay[at]]
                grid, place = self._centred(known[ids], middle[ids], now[ids, :2], now[ids, 2])
                grid = self.update(grid, place, taken, images[at], motion[t, ids])
                known = known.index_put((ids,), grid.to(known.dtype))
                middle = middle.index_put((ids,), place)
            height, log_variance = self.read(known, middle, now, points)
            heights.append(height)
            variances.append(log_variance)
        return torch.stack(heights), torch.stack(variances), (known, middle, poses)
