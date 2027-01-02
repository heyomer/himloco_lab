"""The map of m02 or m03 for many robots at once, from simulated cameras, while a policy walks with it."""

import torch

from .config import Config
from .deception import DeceptionCfg, DeceptiveCamera
from .estimators import MapSharpener, TerrainEstimator, prepare_images
from .model import MapNet
from .raycast import Mesh


class CameraMap:
    def __init__(self, path, mesh: Mesh, num_envs: int, device: str, deception: DeceptionCfg | None = None,
                 clear: torch.Tensor | None = None):  # fmt: skip
        """``path`` is the model.pt of m02 or m03, which does not learn here. Robots that are True in ``clear`` (B,) see the
        real ground, with a camera that never fails."""
        self.device, self.cfg = device, Config()
        checkpoint = torch.load(path, map_location=device, weights_only=True)
        if "map_net" not in checkpoint:
            raise ValueError(f"{path} is not a model of m02 or m03.")
        self.map_net = MapNet(self.cfg.grid, checkpoint["channels"]).to(device)
        self.map_net.load_state_dict(checkpoint["map_net"])
        self.camera = DeceptiveCamera(self.cfg, mesh, num_envs, device, deception, clear)
        self.net = TerrainEstimator(self.cfg.query, self.cfg.grid, grid_memory=checkpoint.get("grid_memory", False)).to(device)
        self.net.load_state_dict(checkpoint["model"])
        self.sharpener = None
        if "sharpener" in checkpoint:
            self.sharpener = MapSharpener(self.cfg.query).to(device)
            self.sharpener.load_state_dict(checkpoint["sharpener"])
        for net in (self.map_net, self.net, self.sharpener):
            if net is not None:
                net.eval().requires_grad_(False)
        self.memory = self.net.start(num_envs, device)

    @torch.no_grad()
    def step(self, position, roll, pitch, yaw, obs, started) -> tuple[torch.Tensor, torch.Tensor]:
        """Height relative to the base and its deviation (B, P) [m]. Call it once per policy step, with the pose of the base
        (B, 3) and (B,), the newest measurements (B, 45) of the policy and the robots (B,) that have just been reset."""
        ids, grids = self.camera.step(position, roll, pitch, yaw, started)
        images = prepare_images(self.map_net, grids)
        out, self.memory = self.net(
            obs[None], started[None], images, torch.zeros_like(ids), ids, self.memory, self.camera.delay[ids]
        )
        out = {k: v[0] for k, v in out.items()}
        height, variance = out["height"], out["variance"]
        if self.sharpener is not None:
            height, log_variance = self.sharpener(out)
            variance = log_variance.exp()
        return height.clamp(self.cfg.grid.empty, self.cfg.grid.max_height), variance.sqrt()
