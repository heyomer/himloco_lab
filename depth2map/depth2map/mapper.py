"""From depth images to the heights that the policy gets."""

from dataclasses import fields, replace

import torch

from .config import CameraCfg, Config
from .fusion import HeightMap
from .geometry import depth_to_points, pixel_rays, points_to_grid
from .model import MapNet


def load_checkpoint(path, device: str, pitch: float | None = None) -> tuple[MapNet, Config]:
    """``pitch`` is the measured tilt of the camera [rad], if it is not the nominal one of the training."""
    state = torch.load(path, map_location=device, weights_only=True)
    saved = state["config"]
    # Only the camera can differ between runs.
    camera = CameraCfg(**{f.name: tuple(v) if isinstance(v := saved["camera"][f.name], list) else v for f in fields(CameraCfg)})
    if pitch is not None:
        camera = replace(camera, pitch=pitch)
    cfg = Config(camera=camera)
    net = MapNet(cfg.grid, state["channels"]).to(device).eval()
    net.load_state_dict(state["model"])
    return net, cfg


class Mapper:
    """Depth images (B, H, W) and odometry in, map out. Without a network it fuses the measured cells alone. With
    ``fill_only`` the network gives the variance and the cells without a point, and measured heights stay as they are."""

    def __init__(self, net: MapNet | None, cfg: Config, num_envs: int, device: str, fill_only: bool = False):
        self.net, self.cfg, self.fill_only = net, cfg, fill_only
        self.map = HeightMap(cfg, num_envs, device)
        self.rays = pixel_rays(cfg.camera, device)

    @torch.no_grad()
    def update(self, depth, position, roll, pitch, yaw):
        points, valid = depth_to_points(depth, self.rays, roll, pitch, self.cfg.camera)
        observed = points_to_grid(points, valid, self.cfg.grid)
        seen = observed > self.cfg.grid.empty
        if self.net is None:
            height, variance = observed, torch.where(seen, 1e-4, torch.inf)
        else:
            height, log_variance = self.net(observed)
            variance = log_variance.exp()
            if self.fill_only:
                height = torch.where(seen, observed, height)
        self.map.update(height, variance, seen, position, yaw)
        return observed

    def query(self, position, yaw, points=None):
        self.map.move(position)
        return self.map.query(position, yaw, points)
