"""What the policy and the critic see of the ground: the true map, one with errors like those of m02, and for j01 the map
that m03 makes from a simulated camera."""

from __future__ import annotations

import torch
import torch.nn.functional as F

from depth2map.camera_map import CameraMap
from depth2map.footholds import confidence, edge_distance
from depth2map.model import CENTRE
from depth2map.raycast import Mesh
from depth2map.robot import DEFAULT_JOINT_POS, feet_in_base, roll_pitch_yaw, soles_from_gravity


class TerrainView:
    def __init__(self, env, points: torch.Tensor, num_y: int, num_x: int, missing: float = 0.2,
                 can_miss: torch.Tensor | None = None, camera_map: str | None = None):
        """``points`` (P, 2) of the map in the heading frame. A share ``missing`` of the robots walks without a map, which
        is drawn again for every episode. Robots that are False in ``can_miss`` (B) always have one. With ``camera_map``, a
        model.pt of m03, all but the share ``true_share`` of the episodes get the map of a camera. Where a robot cannot do
        without a map, the camera always works and sees the real ground."""
        self.env, self.points, self.shape, self.missing = env, points, (num_y, num_x), missing
        self.device = points.device
        self.mesh = Mesh.wrap(env.scene.sensors["contact_forces"]._ground, str(self.device))
        self.robot = env.scene["robot"]
        self._default = torch.tensor(DEFAULT_JOINT_POS, device=self.device)
        n, p = env.num_envs, len(points)
        self.off = torch.zeros(n, dtype=torch.bool, device=self.device)
        self.can_miss = torch.ones_like(self.off) if can_miss is None else can_miss
        self.deviation = torch.zeros(n, p, device=self.device)
        self.error = torch.zeros(n, p, device=self.device)
        self._first = True
        self.true_share = 1.0
        self.by_camera = torch.zeros_like(self.off)
        self.camera = None
        if camera_map is not None:
            self.camera = CameraMap(camera_map, self.mesh, n, str(self.device), clear=~self.can_miss)

    def _smooth(self, n: int, rows: int, cols: int) -> torch.Tensor:
        field = torch.randn(n, 1, rows, cols, device=self.device)
        return F.interpolate(field, size=self.shape, mode="bilinear", align_corners=True).view(n, -1)

    def _new_errors(self, started: torch.Tensor):
        """The distribution of ``imperfect_map`` in depth2map, but the errors stay and change slowly within an episode."""
        ids = started.nonzero().squeeze(1)
        n = len(ids)
        if n:
            level = torch.empty(n, 1, device=self.device).uniform_(-5.3, -3.5)
            self.deviation[ids] = torch.exp(level + 0.6 * self._smooth(n, 4, 5)).clamp(0.004, 0.15)
            self.error[ids] = self._smooth(n, 7, 10)
            self.off[ids] = (torch.rand(n, device=self.device) < self.missing) & self.can_miss[ids]
            if self.camera is not None:
                self.by_camera[ids] = (torch.rand(n, device=self.device) >= self.true_share) & ~self.off[ids]
        # A time constant of about one second.
        self.error = 0.98 * self.error + 0.199 * self._smooth(len(self.error), 7, 10)

    def to_world(self, xy: torch.Tensor, view: dict) -> torch.Tensor:
        """Points (B, N, 2) of the heading frame in the world."""
        c, s = view["cos"].unsqueeze(1), view["sin"].unsqueeze(1)
        x, y = xy.unbind(-1)
        return torch.stack((c * x - s * y, s * x + c * y), dim=-1) + view["base"].unsqueeze(1)

    @torch.no_grad()
    def observe(self, obs: torch.Tensor) -> dict[str, torch.Tensor]:
        """Everything for the newest measurements (B, 45) of the policy. Call it once per step."""
        started = self.env.episode_length_buf == 0
        new = started | self._first
        self._new_errors(new)
        pose = self.robot.data.root_link_pose_w
        roll, pitch, yaw = roll_pitch_yaw(pose[:, 3:7])
        view = {"base": pose[:, :2].clone(), "cos": yaw.cos(), "sin": yaw.sin(), "started": started}
        n = len(pose)
        ground = self.mesh.height(self.to_world(self.points.expand(n, -1, -1), view))
        view["truth"] = (ground - pose[:, 2:3]).clamp(-1.0, 0.6)
        white = torch.randn_like(self.error)
        height = view["truth"] + self.deviation * (0.8 * self.error + 0.4 * white)
        deviation = self.deviation
        if self.camera is not None:
            # It runs for every robot, as its memory has to be there when the next episode uses it.
            seen, unsure = self.camera.step(pose[:, :3], roll, pitch, yaw, obs, new)
            use = self.by_camera.unsqueeze(1)
            height, deviation = torch.where(use, seen, height), torch.where(use, unsure, deviation)
            view["camera_error"] = (seen - view["truth"]).abs().mean(dim=1)
        view["by_camera"], view["off"] = self.by_camera.clone(), self.off.clone()
        off = self.off.unsqueeze(1)
        view["height"] = torch.where(off, CENTRE, height)
        view["sure"] = confidence(torch.where(off, 0.3, deviation) ** 2)
        soles = soles_from_gravity(feet_in_base(obs[:, 9:21] + self._default), obs[:, 6:9])
        view["soles"] = self.to_world(soles[..., :2], view)
        view["edge"] = edge_distance(self.mesh.height, view["soles"]) * 10.0
        self._first = False
        return view
