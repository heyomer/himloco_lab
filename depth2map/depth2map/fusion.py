"""Height map around the robot, built from the predicted local grids.

The map moves with the robot in the odometry frame, but its cells stay fixed in the world: they are addressed modulo
the map size, so a step of the robot only clears the cells that enter at the border. The update is the probabilistic
winner-take-all rule of AME-2, section V: an averaged edge would be a ramp, so a cell is either replaced or kept.

One rule is added. The camera of the Go2 does not see the ground right in front of the feet, so there the network can
only guess, in every image and just before the robot steps on it. A cell that was measured once is therefore only
replaced by a new measurement, never by a guess (``FusionCfg.keep_measured``).
"""

import torch

from .config import Config


class HeightMap:
    """Maps of ``num_envs`` robots. Heights are absolute in the odometry frame."""

    def __init__(self, cfg: Config, num_envs: int, device: str):
        self.cfg, self.device, self.num_envs = cfg, device, num_envs
        n = cfg.fusion.size
        self.height = torch.zeros(num_envs, n, n, device=device)
        self.variance = torch.zeros(num_envs, n, n, device=device)
        self.measured = torch.zeros(num_envs, n, n, dtype=torch.bool, device=device)
        self.corner = torch.zeros(num_envs, 2, dtype=torch.long, device=device)
        self._slots = torch.arange(n, device=device)
        self._fresh = torch.ones(num_envs, dtype=torch.bool, device=device)
        q = cfg.query
        x = torch.arange(round(q.length / q.resolution) + 1, device=device) * q.resolution - q.length / 2
        y = torch.arange(round(q.width / q.resolution) + 1, device=device) * q.resolution - q.width / 2
        # Same order as the height scan of Isaac Lab: x runs fastest.
        gy, gx = torch.meshgrid(y, x, indexing="ij")
        self.query_points = torch.stack((gx, gy), dim=-1).view(-1, 2)

    def reset(self, env_ids: torch.Tensor | None = None):
        """Forget the map of some robots. It starts as flat ground at the next update."""
        self._fresh[slice(None) if env_ids is None else env_ids] = True

    def _world_cells(self, corner: torch.Tensor) -> torch.Tensor:
        """World index (B, 2, size) of the cell that every slot holds along x and along y."""
        n = self.cfg.fusion.size
        return corner.unsqueeze(-1) + torch.remainder(self._slots - corner.unsqueeze(-1), n)

    def move(self, position: torch.Tensor):
        """Keep the maps centred on the robots at ``position`` (B, 3)."""
        f = self.cfg.fusion
        corner = torch.floor(position[:, :2] / f.resolution).long() - f.size // 2
        entered = self._world_cells(corner) != self._world_cells(self.corner)
        clear = entered[:, 0].unsqueeze(2) | entered[:, 1].unsqueeze(1) | self._fresh.view(-1, 1, 1)
        ground = (position[:, 2] + f.start_height).view(-1, 1, 1)
        self.height = torch.where(clear, ground, self.height)
        self.variance = torch.where(clear, f.start_variance, self.variance)
        self.measured &= ~clear
        self.corner = corner
        self._fresh[:] = False

    def update(self, height: torch.Tensor, variance: torch.Tensor, seen: torch.Tensor, position: torch.Tensor,
               yaw: torch.Tensor):
        """Put local grids (B, size_x, size_y), with heights relative to the base, into the maps. ``seen`` tells the cells
        with a measured point from those that the network guessed. A guess can be ruled out with an infinite variance."""
        f, g, n = self.cfg.fusion, self.cfg.grid, self.cfg.fusion.size
        self.move(position)
        centres = (self._world_cells(self.corner) + 0.5) * f.resolution - position[:, :2].unsqueeze(-1)
        x, y = centres[:, 0].unsqueeze(2), centres[:, 1].unsqueeze(1)
        c, s = yaw.cos().view(-1, 1, 1), yaw.sin().view(-1, 1, 1)
        # Look up every map cell in the local grid. The other direction would leave holes in a rotated grid.
        ix = torch.floor((c * x + s * y - g.x_min) / g.resolution).long()
        iy = torch.floor((-s * x + c * y - g.y_min) / g.resolution).long()
        inside = (ix >= 0) & (ix < g.size_x) & (iy >= 0) & (iy < g.size_y)
        index = (ix.clamp(0, g.size_x - 1) * g.size_y + iy.clamp(0, g.size_y - 1)).flatten(1)

        def look_up(grid):
            return grid.flatten(1).gather(1, index).view(-1, n, n)

        new_height = look_up(height) + position[:, 2].view(-1, 1, 1)
        # A single frame may not claim to be much better than the map.
        new_variance = torch.maximum(look_up(variance), f.prior_factor * self.variance)
        accept = (new_variance < f.accept_factor * self.variance) | (new_variance < f.accept_variance)
        win = self.variance / (self.variance + new_variance)
        replace = inside & accept & (torch.rand_like(win) < win)
        seen = look_up(seen)
        if f.keep_measured:
            replace &= seen | ~self.measured
        self.height = torch.where(replace, new_height, self.height)
        self.variance = torch.where(replace, new_variance, self.variance)
        self.measured |= replace & seen

    def _read(self, ix: torch.Tensor, iy: torch.Tensor):
        """Height and variance of world cells (B, N). The variance is infinite outside of the map."""
        n = self.cfg.fusion.size
        a, b = ix - self.corner[:, :1], iy - self.corner[:, 1:]
        inside = (a >= 0) & (a < n) & (b >= 0) & (b < n)
        index = torch.remainder(ix, n) * n + torch.remainder(iy, n)
        height = self.height.flatten(1).gather(1, index)
        return height, torch.where(inside, self.variance.flatten(1).gather(1, index), torch.inf)

    def _smooth(self, ix, iy, height, variance):
        """Replace uncertain cells by the mean of their much more certain neighbours. The map itself stays as it is."""
        f = self.cfg.fusion
        steps = [(a, b) for a in (-1, 0, 1) for b in (-1, 0, 1) if a or b]
        near = [self._read(ix + a, iy + b) for a, b in steps]
        near_height, near_variance = (torch.stack(t) for t in zip(*near))
        sure = near_variance < f.smooth_ratio**2 * variance
        weight = sure / near_variance
        total = weight.sum(0)
        use = (sure.sum(0) >= f.smooth_count) & torch.isfinite(variance)
        mean = (weight * near_height).sum(0) / total.clamp_min(1e-9)
        return torch.where(use, mean, height), torch.where(use, 1.0 / total.clamp_min(1e-9), variance)

    def query(self, position: torch.Tensor, yaw: torch.Tensor, points: torch.Tensor | None = None):
        """Height relative to the base and variance at points (..., 2) of the heading frame, by default those of the
        policy. Points outside of the map are flat ground with the start variance."""
        f = self.cfg.fusion
        points = self.query_points if points is None else points
        shape = points.shape[:-1]
        px, py = points.reshape(-1, 2).unbind(-1)
        c, s = yaw.cos().unsqueeze(1), yaw.sin().unsqueeze(1)
        ix = torch.floor((c * px - s * py + position[:, :1]) / f.resolution).long()
        iy = torch.floor((s * px + c * py + position[:, 1:2]) / f.resolution).long()
        height, variance = self._read(ix, iy)
        if f.smooth_count > 0:
            height, variance = self._smooth(ix, iy, height, variance)
        height = height - position[:, 2:3]
        inside = torch.isfinite(variance)
        height = torch.where(inside, height, f.start_height)
        variance = torch.where(inside, variance, f.start_variance)
        return height.view(-1, *shape), variance.view(-1, *shape)
