"""Rotations and the projection of depth images onto the local grid. All tensors are batched."""

import torch

from .config import CameraCfg, GridCfg


def rotation(roll: torch.Tensor, pitch: torch.Tensor, yaw: torch.Tensor) -> torch.Tensor:
    """Rotation matrices Rz(yaw) Ry(pitch) Rx(roll). A positive pitch lowers the nose."""
    cr, sr, cp, sp, cy, sy = roll.cos(), roll.sin(), pitch.cos(), pitch.sin(), yaw.cos(), yaw.sin()
    return torch.stack(
        (
            torch.stack((cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr), -1),
            torch.stack((sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr), -1),
            torch.stack((-sp, cp * sr, cp * cr), -1),
        ),
        -2,
    )


def pixel_rays(camera: CameraCfg, device) -> torch.Tensor:
    """Ray of every pixel (H, W, 3) in the camera body frame: x forward, y left, z up, with x = 1."""
    u = (torch.arange(camera.width, device=device) + 0.5 - camera.width / 2) / camera.focal
    v = (torch.arange(camera.height, device=device) + 0.5 - camera.height / 2) / camera.focal
    v, u = torch.meshgrid(v, u, indexing="ij")
    return torch.stack((torch.ones_like(u), -u, -v), dim=-1)


def cell_centres(grid: GridCfg, device) -> torch.Tensor:
    """Centres (size_x, size_y, 2) of the local grid."""
    x = grid.x_min + (torch.arange(grid.size_x, device=device) + 0.5) * grid.resolution
    y = grid.y_min + (torch.arange(grid.size_y, device=device) + 0.5) * grid.resolution
    return torch.stack(torch.meshgrid(x, y, indexing="ij"), dim=-1)


def depth_to_points(depth: torch.Tensor, rays: torch.Tensor, roll, pitch, camera: CameraCfg, tilt=None):
    """Points (B, N, 3) in the gravity aligned base frame and their validity, from depth images (B, H, W).

    ``roll`` and ``pitch`` (B,) are those of the base, as the IMU reports them. Depth is along the optical axis.
    ``tilt`` (B,) replaces the pitch of the camera, if it differs between the images.
    """
    zero = torch.zeros_like(roll)
    mount = rotation(zero, zero + camera.pitch if tilt is None else tilt, zero)
    base = rotation(roll, pitch, zero)
    points = (depth.unsqueeze(-1) * rays).flatten(1, 2)
    points = points @ mount.transpose(1, 2) + points.new_tensor(camera.position)
    valid = (depth >= camera.min_depth) & (depth <= camera.max_depth)
    return points @ base.transpose(1, 2), valid.flatten(1)


def points_to_grid(points: torch.Tensor, valid: torch.Tensor, grid: GridCfg) -> torch.Tensor:
    """Highest point of every cell (B, size_x, size_y), ``grid.empty`` in cells without a point."""
    ix = torch.floor((points[..., 0] - grid.x_min) / grid.resolution).long()
    iy = torch.floor((points[..., 1] - grid.y_min) / grid.resolution).long()
    inside = valid & (ix >= 0) & (ix < grid.size_x) & (iy >= 0) & (iy < grid.size_y)
    cells = grid.size_x * grid.size_y
    # Points outside go to one extra cell, which keeps the shapes fixed.
    index = torch.where(inside, ix * grid.size_y + iy, cells)
    z = points[..., 2].clamp(grid.empty, grid.max_height)
    out = torch.full((len(points), cells + 1), grid.empty, device=points.device)
    out.scatter_reduce_(1, index, z, reduce="amax")
    return out[:, :cells].view(-1, grid.size_x, grid.size_y)
