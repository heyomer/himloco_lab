"""Errors of the depth camera and of the projected grid.

``seen_by_right_imager`` and the noise that grows with depth come from sensors2heightmap-isaaclab (IIT DLS Lab,
BSD-3-Clause, sensors/realsense_d435.py). The errors at depth edges and the blobs follow SuperVisualMimic (Apache-2.0,
terrain/depth_noise.py), which took them from PHP. The errors of the grid are those of AME-2, appendix B.
"""

import torch
import torch.nn.functional as F

from .config import CameraCfg, GridCfg, NoiseCfg


def seen_by_right_imager(depth: torch.Tensor, camera: CameraCfg) -> torch.Tensor:
    """Pixels whose point the right imager of the stereo pair also sees."""
    inf = torch.tensor(float("inf"), device=depth.device, dtype=depth.dtype)
    column = torch.arange(depth.shape[-1], device=depth.device, dtype=depth.dtype) + 0.5
    x = torch.where(depth > 0.0, column - camera.focal * camera.baseline / depth.clamp_min(1e-6), -inf)
    landing = torch.where(depth > 0.0, x, inf).flip(-1).cummin(-1).values.flip(-1)
    right_of = torch.cat((landing[..., 1:], inf.expand_as(landing[..., :1])), -1)
    return (x >= 0.0) & (right_of > x)


def camera_noise(depth: torch.Tensor, camera: CameraCfg, cfg: NoiseCfg) -> torch.Tensor:
    """Depth images (B, H, W) as a D435 would give them. Zero means no depth, also in the input."""
    b, h, w = depth.shape
    seen = (depth > 0.0) & seen_by_right_imager(depth, camera)

    # Edges: places where the surface is not one plane. The inverse depth of a plane is linear in the image, so its
    # second difference is zero, also on ground that is seen at a shallow angle.
    inverse = 1.0 / torch.where(depth > 0.0, depth, 10.0).unsqueeze(1)
    padded = F.pad(inverse, (1, 1, 1, 1), mode="replicate")
    bend_v = (padded[:, :, 2:, 1:-1] + padded[:, :, :-2, 1:-1] - 2.0 * inverse).abs()
    bend_u = (padded[:, :, 1:-1, 2:] + padded[:, :, 1:-1, :-2] - 2.0 * inverse).abs()
    edge = (torch.maximum(bend_u, bend_v) / inverse**2).squeeze(1) > cfg.edge_jump
    row = torch.arange(h, device=depth.device).view(1, h, 1) + torch.randint(-1, 2, depth.shape, device=depth.device)
    col = torch.arange(w, device=depth.device).view(1, 1, w) + torch.randint(-1, 2, depth.shape, device=depth.device)
    index = (row.clamp(0, h - 1) * w + col.clamp(0, w - 1)).flatten(1)
    neighbour = depth.flatten(1).gather(1, index).view_as(depth)
    chance = torch.rand_like(depth)
    depth = torch.where(edge & (chance < cfg.edge_shuffle), neighbour, depth)
    lost = edge & (chance > 1.0 - cfg.edge_dropout)

    # Smooth blobs without depth, in a random share of the images.
    field = F.interpolate(torch.randn(b, 1, 4, 5, device=depth.device), size=(h, w), mode="bicubic", align_corners=True)
    level = torch.quantile(field[: min(b, 64)].flatten()[::4][:1_000_000], cfg.hole_share)
    lost |= field.squeeze(1) < level

    noisy = depth + cfg.depth_std * depth**2 * torch.randn_like(depth)
    lost |= torch.rand_like(depth) < cfg.dropout * torch.rand(b, 1, 1, device=depth.device)
    return torch.where(seen & (depth > 0.0) & ~lost, noisy, 0.0)


def point_noise(points: torch.Tensor, valid: torch.Tensor, grid: GridCfg, cfg: NoiseCfg):
    """Remove points and give a few a random height. The shares differ from image to image."""
    b = len(points)
    valid = valid & (torch.rand_like(points[..., 0]) >= cfg.missing_points * torch.rand(b, 1, device=points.device))
    wild = torch.rand_like(points[..., 0]) < cfg.outliers * torch.rand(b, 1, device=points.device)
    height = torch.empty_like(points[..., 2]).uniform_(grid.empty, grid.max_height)
    points = torch.cat((points[..., :2], torch.where(wild, height, points[..., 2]).unsqueeze(-1)), dim=-1)
    return points, valid


def crop(observed: torch.Tensor, grid: GridCfg, cfg: NoiseCfg) -> torch.Tensor:
    """Empty a random strip along each border of some grids."""
    b, nx, ny = observed.shape
    x = torch.arange(nx, device=observed.device).view(1, nx, 1)
    y = torch.arange(ny, device=observed.device).view(1, 1, ny)

    def strip(n):
        on = torch.rand(b, 1, 1, device=observed.device) < cfg.crop
        return on * torch.rand(b, 1, 1, device=observed.device) * 0.5 * n

    keep = (x >= strip(nx)) & (x < nx - strip(nx)) & (y >= strip(ny)) & (y < ny - strip(ny))
    return torch.where(keep, observed, grid.empty)
