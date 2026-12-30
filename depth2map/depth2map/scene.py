"""A camera on the Go2 over random terrain: poses, depth images and the true map below them."""

import torch

from .config import Config
from .geometry import cell_centres, depth_to_points, pixel_rays, points_to_grid, rotation
from .noise import camera_noise, crop, point_noise
from .raycast import Mesh
from .terrain import TILE, make_terrain


class Scene:
    def __init__(self, cfg: Config, mesh: Mesh, centres: torch.Tensor, device: str):
        self.cfg, self.mesh, self.centres, self.device = cfg, mesh, centres, device
        self.rays = pixel_rays(cfg.camera, device)
        self.cells = cell_centres(cfg.grid, device)
        x = torch.linspace(-0.25, 0.25, 5, device=device)
        y = torch.linspace(-0.15, 0.15, 3, device=device)
        self.footprint = torch.stack(torch.meshgrid(x, y, indexing="ij"), -1).view(-1, 2)

    @classmethod
    def random(cls, cfg: Config, rows: int, seed: int, device: str, only: str | None = None) -> "Scene":
        vertices, faces, centres, kinds = make_terrain(rows, seed, only)
        scene = cls(cfg, Mesh(vertices, faces, device), torch.tensor(centres, device=device), device)
        scene.kinds = kinds
        return scene

    def world(self, xy: torch.Tensor, yaw: torch.Tensor, position: torch.Tensor) -> torch.Tensor:
        """Points (..., 2) of the heading frame in the world, for robots at position (B, 2 or 3) with yaw (B,)."""
        c, s = (t.view(-1, *[1] * (xy.dim() - 1)) for t in (yaw.cos(), yaw.sin()))
        xy = xy.unsqueeze(0)
        x, y = c * xy[..., 0] - s * xy[..., 1], s * xy[..., 0] + c * xy[..., 1]
        shape = (-1, *[1] * (xy.dim() - 2))
        return torch.stack((x + position[:, 0].view(shape), y + position[:, 1].view(shape)), dim=-1)

    def support(self, position: torch.Tensor, yaw: torch.Tensor):
        """Height, roll and pitch of a plane through the ground below the body. Deep holes do not carry the robot."""
        z = self.mesh.height(self.world(self.footprint, yaw, position))
        high = z.quantile(0.75, dim=1, keepdim=True)
        z = torch.where(z < high - 0.4, high, z)
        mean = z.mean(1)
        x, y = self.footprint[:, 0], self.footprint[:, 1]
        dx, dy = ((z * t).sum(1) / (t * t).sum() for t in (x, y))
        return mean, dy.atan(), -dx.atan()  # roll, pitch (positive lowers the nose)

    def random_poses(self, n: int):
        """Poses of a robot that stands or walks somewhere: position (n, 3), roll, pitch and yaw (n,)."""

        def u(a, b):
            return torch.empty(n, device=self.device).uniform_(a, b)

        tile = self.centres[torch.randint(len(self.centres), (n,), device=self.device)]
        position = tile + torch.stack((u(-TILE / 2, TILE / 2), u(-TILE / 2, TILE / 2)), 1)
        yaw = u(-torch.pi, torch.pi)
        ground, roll, pitch = self.support(position, yaw)
        # The body follows the ground only partly.
        roll = (roll * u(0.0, 1.0)).clamp(-0.5, 0.5) + torch.randn(n, device=self.device) * 0.06
        pitch = (pitch * u(0.2, 1.1)).clamp(-0.6, 0.6) + torch.randn(n, device=self.device) * 0.08
        return torch.cat((position, (ground + u(0.24, 0.42)).unsqueeze(1)), 1), roll, pitch, yaw

    def render(self, position, roll, pitch, yaw, shift=None, tilt=None, camera_pitch=None) -> torch.Tensor:
        """Exact depth images (B, H, W) along the optical axis, zero without a hit in range. ``shift`` (B, 3) and
        ``tilt`` (B, 3) are the errors of the camera mount, ``camera_pitch`` (B,) replaces its pitch."""
        camera, zero = self.cfg.camera, torch.zeros_like(yaw)
        base = rotation(roll, pitch, yaw)
        offset = torch.tensor(camera.position, device=self.device).expand(len(yaw), 3)
        tilt = torch.zeros(len(yaw), 3, device=self.device) if tilt is None else tilt
        if shift is not None:
            offset = offset + shift
        mount = rotation(zero, zero + camera.pitch if camera_pitch is None else camera_pitch, zero) @ rotation(*tilt.unbind(1))
        origin = position + (base @ offset.unsqueeze(-1)).squeeze(-1)
        length = self.rays.norm(dim=-1)
        directions = torch.einsum("bij,hwj->bhwi", base @ mount, self.rays / length.unsqueeze(-1))
        distance = self.mesh.cast(origin.view(-1, 1, 1, 3).expand_as(directions), directions, camera.max_depth * 2)
        return torch.where(distance > 0.0, distance / length, 0.0)

    def observe(self, position, roll, pitch, yaw, noisy: bool = True, camera_pitch=None) -> torch.Tensor:
        """Local grid (B, size_x, size_y) of heights relative to the base, as the robot would measure it.
        ``camera_pitch`` (B,) replaces the pitch of the camera, and the robot knows it."""
        cfg, noise, n = self.cfg, self.cfg.noise, len(yaw)
        if not noisy:
            depth = self.render(position, roll, pitch, yaw, camera_pitch=camera_pitch)
            points, valid = depth_to_points(depth, self.rays, roll, pitch, cfg.camera, camera_pitch)
            return points_to_grid(points, valid, cfg.grid)

        def u(scale, *shape):
            return (2.0 * torch.rand(n, *shape, device=self.device) - 1.0) * scale

        depth = self.render(position, roll, pitch, yaw, u(noise.mount_shift, 3), u(noise.mount_tilt, 3), camera_pitch)
        depth = camera_noise(depth, cfg.camera, noise)
        measured = roll + u(noise.imu_tilt), pitch + u(noise.imu_tilt)
        points, valid = depth_to_points(depth, self.rays, *measured, cfg.camera, camera_pitch)
        points, valid = point_noise(points, valid, cfg.grid, noise)
        points = points + torch.stack((u(0.0), u(0.0), u(noise.height_offset)), 1).unsqueeze(1)
        return crop(points_to_grid(points, valid, cfg.grid), cfg.grid, noise)

    def truth(self, position, yaw, points: torch.Tensor | None = None) -> torch.Tensor:
        """True heights relative to the base at the local cells, or at other points (..., 2) of the heading frame."""
        xy = self.world(self.cells if points is None else points, yaw, position)
        z = self.mesh.height(xy) - position[:, 2].view(-1, *[1] * (xy.dim() - 2))
        return z.clamp(self.cfg.grid.empty, self.cfg.grid.max_height)

    def sample(self, n: int):
        """Training pairs: noisy local grids and true ones."""
        position, roll, pitch, yaw = self.random_poses(n)
        change = (2.0 * torch.rand(n, device=self.device) - 1.0) * self.cfg.noise.pitch_range
        observed = self.observe(position, roll, pitch, yaw, camera_pitch=self.cfg.camera.pitch + change)
        return observed, self.truth(position, yaw)
