"""A depth camera on walking robots that is sometimes wrong, while the feet stand on the real ground.

Every episode draws what the camera sees: the ground, grass above it, or water that looks like a hole. On top of that,
the camera can fail for some seconds or sit badly on the robot. The physics never changes. Grass needs no mesh of its
own: a surface that lies h above the ground is hit by the rays that start h lower.
"""

from dataclasses import dataclass
from math import radians

import torch

from .config import Config
from .geometry import depth_to_points, pixel_rays, points_to_grid, rotation
from .noise import camera_noise, crop, point_noise
from .raycast import Mesh

CLEAN, GRASS, WATER = 0, 1, 2
KINDS = ("clean", "grass", "water")
WORKING, OFF, BLACK, COVERED, NOISY = 0, 1, 2, 3, 4
CAMERA_HEIGHT = 0.43


@dataclass(frozen=True)
class DeceptionCfg:
    grass: float = 0.35  # share of the episodes
    water: float = 0.10
    everywhere: float = 0.05  # share of those episodes with grass or water everywhere, otherwise in patches
    grass_height: tuple[float, float] = (0.05, 0.30)
    grass_blades: float = 0.12  # standard deviation of the seen height, as a share of the grass height
    grass_gaps: float = 0.3  # largest share of the rays that reach the ground
    water_depth: tuple[float, float] = (0.2, 0.6)  # the ray gets longer by this share
    water_missing: float = 0.8  # largest share of the pixels on water without depth
    fail_rate: float = 0.03  # camera failures per second
    fail_time: tuple[float, float] = (0.5, 8.0)
    bad_mount: float = 0.10  # share of the episodes with a camera that was moved
    bad_mount_shift: float = 0.05
    bad_mount_tilt: float = radians(4.0)
    image_every: int = 5  # steps of the policy between two images
    delay: tuple[int, int] = (1, 4)  # steps until an image arrives


class DeceptiveCamera:
    """Call ``step`` once per policy step. It returns the robots that receive an image and their local grids."""

    def __init__(self, cfg: Config, mesh: Mesh, num_envs: int, device: str, deception: DeceptionCfg | None = None,
                 clear: torch.Tensor | None = None):  # fmt: skip
        """Robots that are True in ``clear`` (B,) never get grass, water, a failure or a camera that was moved."""
        self.cfg, self.mesh, self.n, self.device = cfg, mesh, num_envs, device
        self.d = deception or DeceptionCfg()
        self.clear = torch.zeros(num_envs, dtype=torch.bool, device=device) if clear is None else clear
        self.rays = pixel_rays(cfg.camera, device)
        n = num_envs
        self.kind = torch.zeros(n, dtype=torch.long, device=device)
        self.amount = torch.zeros(n, device=device)  # height of the grass or extra length of the rays on water
        self.gaps = torch.zeros(n, device=device)
        self.threshold = torch.zeros(n, device=device)
        self.waves = torch.zeros(n, 3, 3, device=device)
        self.shift = torch.zeros(n, 3, device=device)
        self.tilt = torch.zeros(n, 3, device=device)
        self.pitch = torch.zeros(n, device=device)
        self.state = torch.zeros(n, dtype=torch.long, device=device)
        self.fail_left = torch.zeros(n, device=device)
        self.waiting = torch.full((n, cfg.grid.size_x, cfg.grid.size_y), cfg.grid.empty, device=device)
        self.has_image = torch.zeros(n, dtype=torch.bool, device=device)
        # Not all robots take their images at the same time, and the delay differs between them.
        env = torch.arange(n, device=device)
        phase = env % self.d.image_every
        delay = self.d.delay[0] + (env // self.d.image_every) % (self.d.delay[1] - self.d.delay[0] + 1)
        self.delay = delay
        self.take = [(phase == p).nonzero().squeeze(1) for p in range(self.d.image_every)]
        self.arrive = [((phase + delay) % self.d.image_every == p).nonzero().squeeze(1) for p in range(self.d.image_every)]
        self.count = 0
        self.reset(env)

    def _u(self, n: int, low: float, high: float, *shape):
        return torch.empty(n, *shape, device=self.device).uniform_(low, high)

    def reset(self, ids: torch.Tensor):
        d, n, noise = self.d, len(ids), self.cfg.noise
        if n == 0:
            return
        draw = self._u(n, 0.0, 1.0)
        kind = torch.where(draw < d.grass, GRASS, torch.where(draw < d.grass + d.water, WATER, CLEAN))
        kind = torch.where(self.clear[ids], CLEAN, kind)
        self.kind[ids] = kind
        amount = torch.where(kind == GRASS, self._u(n, *d.grass_height), self._u(n, *d.water_depth))
        self.amount[ids] = torch.where(kind == CLEAN, 0.0, amount)
        self.gaps[ids] = self._u(n, 0.0, 1.0) * torch.where(kind == GRASS, d.grass_gaps, d.water_missing)
        self.threshold[ids] = torch.where(self._u(n, 0.0, 1.0) < d.everywhere, -10.0, self._u(n, -0.8, 0.8))
        # Wave length of 2 to 5 m in a random direction, and a random phase.
        angle, k = self._u(n, 0.0, 6.2832, 3), 6.2832 / self._u(n, 2.0, 5.0, 3)
        self.waves[ids] = torch.stack((k * angle.cos(), k * angle.sin(), self._u(n, 0.0, 6.2832, 3)), dim=-1)
        bad = ((self._u(n, 0.0, 1.0) < d.bad_mount) & ~self.clear[ids]).unsqueeze(1)
        self.shift[ids] = self._u(n, -1.0, 1.0, 3) * torch.where(bad, d.bad_mount_shift, noise.mount_shift)
        self.tilt[ids] = self._u(n, -1.0, 1.0, 3) * torch.where(bad, d.bad_mount_tilt, noise.mount_tilt)
        self.pitch[ids] = self.cfg.camera.pitch + self._u(n, -1.0, 1.0) * noise.pitch_range
        self.state[ids] = WORKING
        self.fail_left[ids] = 0.0
        self.has_image[ids] = False

    def covered(self, xy: torch.Tensor, ids: torch.Tensor) -> torch.Tensor:
        """Whether world points (n, ..., 2) of the robots ``ids`` lie in their patches of grass or water."""
        shape = (-1, *[1] * (xy.dim() - 2))
        total = torch.zeros_like(xy[..., 0])
        for wave in self.waves[ids].unbind(1):
            a, b, c = (v.view(shape) for v in wave.unbind(-1))
            total += torch.sin(a * xy[..., 0] + b * xy[..., 1] + c)
        return (total > self.threshold[ids].view(shape)) & (self.kind[ids] != CLEAN).view(shape)

    def seen_offset(self, xy: torch.Tensor) -> torch.Tensor:
        """How far the surface that the camera sees lies above the ground, at world points (num_envs, ..., 2)."""
        ids = torch.arange(self.n, device=self.device)
        offset = torch.where(self.kind == WATER, -self.amount * CAMERA_HEIGHT, self.amount)
        return self.covered(xy, ids) * offset.view(-1, *[1] * (xy.dim() - 2))

    def _render(self, ids, position, roll, pitch, yaw) -> torch.Tensor:
        camera, zero = self.cfg.camera, torch.zeros_like(yaw)
        base = rotation(roll, pitch, yaw)
        offset = position.new_tensor(camera.position) + self.shift[ids]
        mount = rotation(zero, self.pitch[ids], zero) @ rotation(*self.tilt[ids].unbind(1))
        origin = position + (base @ offset.unsqueeze(-1)).squeeze(-1)
        length = self.rays.norm(dim=-1)
        rays = torch.einsum("bij,hwj->bhwi", base @ mount, self.rays / length.unsqueeze(-1))
        start = origin.view(-1, 1, 1, 3).expand_as(rays).contiguous()
        far = camera.max_depth * 2
        ground = self.mesh.cast(start, rays, far)
        kind, amount, gaps = (v[ids].view(-1, 1, 1) for v in (self.kind, self.amount, self.gaps))
        chance = torch.rand_like(ground)
        distance = ground.clone()

        grassy = (self.kind[ids] == GRASS).nonzero().squeeze(1)
        if len(grassy):
            s, r, a = start[grassy].clone(), rays[grassy], amount[grassy]
            blades = 1.0 + self.d.grass_blades * torch.randn_like(ground[grassy])
            s[..., 2] -= a * blades
            top = self.mesh.cast(s, r, far)
            hit = (top > 0.0) & self.covered((s + top.unsqueeze(-1) * r)[..., :2], ids[grassy])
            low = ground[grassy]
            use = hit & (chance[grassy] >= gaps[grassy]) & ((low <= 0.0) | (top < low))
            distance[grassy] = torch.where(use, top, low)
        wet = (kind == WATER) & (ground > 0.0) & self.covered((start + ground.unsqueeze(-1) * rays)[..., :2], ids)
        distance = torch.where(wet, torch.where(chance < gaps, -1.0, ground * (1.0 + amount)), distance)
        return torch.where(distance > 0.0, distance / length, 0.0)

    def _observe(self, ids, position, roll, pitch, yaw) -> torch.Tensor:
        cfg, noise, n = self.cfg, self.cfg.noise, len(ids)
        depth = camera_noise(self._render(ids, position, roll, pitch, yaw), cfg.camera, noise)
        state = self.state[ids].view(-1, 1, 1)
        depth = torch.where(state == BLACK, 0.0, depth)
        depth = torch.where(state == COVERED, self._u(n, 0.2, 0.5, 1, 1) + 0.01 * torch.randn_like(depth), depth)
        wild = (state == NOISY) & (torch.rand_like(depth) < 0.5)
        depth = torch.where(wild, torch.empty_like(depth).uniform_(cfg.camera.min_depth, cfg.camera.max_depth), depth)
        measured = roll + self._u(n, -1.0, 1.0) * noise.imu_tilt, pitch + self._u(n, -1.0, 1.0) * noise.imu_tilt
        points, valid = depth_to_points(depth, self.rays, *measured, cfg.camera, self.pitch[ids])
        points, valid = point_noise(points, valid, cfg.grid, noise)
        points[..., 2] += self._u(n, -1.0, 1.0, 1) * noise.height_offset
        return crop(points_to_grid(points, valid, cfg.grid), cfg.grid, noise)

    @torch.no_grad()
    def step(self, position, roll, pitch, yaw, started: torch.Tensor, dt: float = 0.02):
        """Poses of the base (B, 3) and (B,), and the robots that have just been reset."""
        d = self.d
        self.reset(started.nonzero().squeeze(1))
        # Failures begin and end at any time.
        self.fail_left -= dt
        self.state[self.fail_left <= 0.0] = WORKING
        fails = (self.state == WORKING) & (self._u(self.n, 0.0, 1.0) < d.fail_rate * dt) & ~self.clear
        self.state = torch.where(fails, torch.randint(1, 5, (self.n,), device=self.device), self.state)
        self.fail_left = torch.where(fails, self._u(self.n, *d.fail_time), self.fail_left)

        now = self.count % d.image_every
        self.count += 1
        # An image arrives before the next one is taken, as no delay is longer than the time between two images.
        ids = self.arrive[now]
        ids = ids[self.has_image[ids] & (self.state[ids] != OFF)]
        grids = self.waiting[ids].clone()
        self.has_image[ids] = False
        take = self.take[now]
        if len(take):
            self.waiting[take] = self._observe(take, position[take], roll[take], pitch[take], yaw[take])
            self.has_image[take] = True
        return ids, grids
