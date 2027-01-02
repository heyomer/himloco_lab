"""The map of one robot while it walks, one policy step after another. ``scripts/run_map.py`` connects it to the robot.

Both ways get the same depth images and the network of m01, which completes one image:

    LearnedMap   m02: what the camera has seen and what the legs feel, in the memory of the network. Needs no odometry.
    FusedMap     the rules of AME-2 in a grid that stays in the world. Needs the position of the robot.
"""

from dataclasses import replace

import torch

from .config import Config
from .estimators import MapSharpener, TerrainEstimator, prepare_images

from .geometry import depth_to_points, pixel_rays, points_to_grid
from .grid_memory import RECENT
from .mapper import Mapper
from .model import MapNet


class _OneRobot:
    def __init__(self, path, device: str = "cpu", pitch: float | None = None):
        """``path`` is the model.pt of m02, which also holds m01. ``pitch`` [rad] is the measured tilt of the camera."""
        self.device, self.cfg = device, Config()
        if pitch is not None:
            self.cfg = replace(self.cfg, camera=replace(self.cfg.camera, pitch=pitch))
        self.checkpoint = torch.load(path, map_location=device, weights_only=True)
        if "map_net" not in self.checkpoint:
            raise ValueError(f"{path} is not a model of m02.")
        self.map_net = MapNet(self.cfg.grid, self.checkpoint["channels"]).to(device).eval()
        self.map_net.load_state_dict(self.checkpoint["map_net"])
        self.rays = pixel_rays(self.cfg.camera, device)

    def _tensor(self, values) -> torch.Tensor:
        return torch.as_tensor(values, dtype=torch.float32, device=self.device).unsqueeze(0)


def tilt_from_gravity(gravity: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Roll and pitch (B,) from the direction of gravity (B, 3) in the base frame."""
    x, y, z = (gravity / gravity.norm(dim=-1, keepdim=True).clamp_min(1e-6)).unbind(-1)
    return torch.atan2(-y, -z), torch.asin(x.clamp(-1.0, 1.0))


class LearnedMap(_OneRobot):
    def __init__(self, path, device: str = "cpu", pitch: float | None = None):
        super().__init__(path, device, pitch)
        grid_memory = self.checkpoint.get("grid_memory", False)
        self.net = TerrainEstimator(self.cfg.query, self.cfg.grid, grid_memory=grid_memory).to(device).eval()
        self.net.load_state_dict(self.checkpoint["model"])
        self.sharpener = None
        if "sharpener" in self.checkpoint:
            self.sharpener = MapSharpener(self.cfg.query).to(device).eval()
            self.sharpener.load_state_dict(self.checkpoint["sharpener"])
        self.reset()

    def reset(self):
        self.memory, self.started = self.net.start(1, self.device), True

    @torch.no_grad()
    def step(
        self, obs, image=None, image_gravity=None, image_age=2, position=None, yaw=None, image_position=None, image_yaw=None
    ):
        """``obs`` (45,) of this policy step and, if one has arrived since the last step, the depth image (60, 106) with the
        direction of gravity (3,) when it was taken and its age in policy steps. Returns height and deviation (693,) of the map in m. The poses are
        only for ``FusedMap``."""
        images = torch.zeros(0, 3, self.cfg.grid.size_x, self.cfg.grid.size_y, device=self.device)
        if image is not None:
            tilt = tilt_from_gravity(self._tensor(image_gravity))
            points = depth_to_points(self._tensor(image), self.rays, *tilt, self.cfg.camera)
            images = prepare_images(self.map_net, points_to_grid(*points, self.cfg.grid))
        zero = torch.zeros(len(images), dtype=torch.long, device=self.device)
        age = zero + min(max(int(image_age), 0), RECENT - 1)
        started = torch.full((1, 1), self.started, device=self.device)
        out, self.memory = self.net(self._tensor(obs)[None], started, images, zero, zero, self.memory, age)
        self.started = False
        out = {k: v[0] for k, v in out.items()}
        height, variance = out["height"], out["variance"]
        if self.sharpener:
            height, log_variance = self.sharpener(out)
            variance = log_variance.exp()
        return height[0].clamp(self.cfg.grid.empty, self.cfg.grid.max_height), variance[0].sqrt()


class FusedMap(_OneRobot):
    needs_position = True

    def __init__(self, path, device: str = "cpu", pitch: float | None = None):
        super().__init__(path, device, pitch)
        self.reset()

    def reset(self):
        self.mapper = Mapper(self.map_net, self.cfg, 1, self.device)

    @torch.no_grad()
    def step(
        self, obs, image=None, image_gravity=None, image_age=2, position=None, yaw=None, image_position=None, image_yaw=None
    ):
        """As ``LearnedMap.step``, with the pose of the base now and when the image was taken."""
        if image is not None:
            tilt = tilt_from_gravity(self._tensor(image_gravity))
            self.mapper.update(self._tensor(image), self._tensor(image_position), *tilt, self._tensor(image_yaw))
        height, variance = self.mapper.query(self._tensor(position), self._tensor(yaw))
        return height[0].clamp(self.cfg.grid.empty, self.cfg.grid.max_height), variance[0].sqrt()
