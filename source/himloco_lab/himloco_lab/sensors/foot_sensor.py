"""Contact sensor of the Go2 that also measures the feet at physics rate, on any terrain.

Extends the foot sensor of the soft-landing branch of unitree_rl_lab, which was written for flat ground: one ray per
foot is now cast down onto the terrain.
"""

from __future__ import annotations

import torch
import types

from isaaclab.sensors import ContactSensor, ContactSensorCfg, RayCaster
from isaaclab.utils import configclass
from isaaclab.utils.math import quat_apply
from isaaclab.utils.warp import raycast_mesh

FOOT_NAMES = ["FL_foot", "FR_foot", "RL_foot", "RR_foot"]


class Go2FootSensor(ContactSensor):
    """All buffers have the shape (num_envs, 4), in the order of ``FOOT_NAMES``.

    Current state:
        height: distance from the sole to the ground right below it [m], zero in contact.
        velocity_z: vertical speed of the sole in the world frame, positive upwards [m/s].
        in_contact: whether the foot touches something.
        ground_z: height of the ground below the foot in the world frame [m].

    Last step, where a step is a landing after at least ``min_air_time``:
        landing_speed: downward speed of the sole on the last physics tick before contact [m/s].
        swing_height: highest point of the sole above the highest ground it passed over, from lift-off to landing [m].
        impact_force: peak vertical contact force in the first ``impact_window`` seconds of contact [N].
        step_age: time since the landing [s], infinite before the first step.
    """

    cfg: Go2FootSensorCfg

    def _initialize_impl(self):
        super()._initialize_impl()
        ids, _ = self.find_bodies(FOOT_NAMES, preserve_order=True)
        self._feet = torch.tensor(ids, device=self._device, dtype=torch.long)
        self._ground = self._load_ground()
        self._allocate()

    def _load_ground(self):
        """Warp mesh of the terrain, read by the loader of the Isaac Lab ray caster."""
        loader = types.SimpleNamespace(
            cfg=types.SimpleNamespace(mesh_prim_paths=[self.cfg.ground_prim_path]), device=self._device, meshes={}
        )
        RayCaster._initialize_warp_meshes(loader)
        # Newer versions share the meshes between all ray casters, Isaac Lab 2.3.0 keeps them in the instance.
        return getattr(RayCaster, "meshes", loader.meshes)[self.cfg.ground_prim_path]

    def _allocate(self):
        shape = (self._num_envs, 4)

        def zeros():
            return torch.zeros(shape, device=self._device)

        # Collision sphere center relative to the foot frame, from the Go2 URDF.
        self._center_offset_b = torch.zeros((*shape, 3), device=self._device)
        self._center_offset_b[..., 0] = -0.002
        self._ray_offset = torch.tensor([0.0, 0.0, 1.0], device=self._device)
        self._ray_directions = torch.tensor([0.0, 0.0, -1.0], device=self._device).repeat(*shape, 1)
        self._impact_ticks = max(1, round(self.cfg.impact_window / self._sim_physics_dt))

        self.height, self.velocity_z, self.ground_z = zeros(), zeros(), zeros()
        self.in_contact = torch.zeros(shape, device=self._device, dtype=torch.bool)
        self.landing_speed, self.swing_height, self.impact_force = zeros(), zeros(), zeros()
        self.step_age = torch.full(shape, torch.inf, device=self._device)

        self._seen_ground = torch.zeros_like(self.in_contact)
        self._down_speed, self._air_time = zeros(), zeros()
        self._peak_sole, self._peak_ground = zeros(), zeros()
        self._contact_ticks = torch.zeros(shape, device=self._device, dtype=torch.long)

    def reset(self, env_ids=None):
        super().reset(env_ids)
        ids = slice(None) if env_ids is None else env_ids
        for buffer in (
            self.height,
            self.velocity_z,
            self.in_contact,
            self.landing_speed,
            self.swing_height,
            self.impact_force,
            self._seen_ground,
            self._down_speed,
            self._air_time,
            self._peak_sole,
            self._peak_ground,
            self._contact_ticks,
        ):
            buffer[ids] = 0
        self.step_age[ids] = torch.inf

    def _sole_motion(self) -> tuple[torch.Tensor, torch.Tensor]:
        """World position and vertical speed of the bottom point of each spherical foot."""
        view = self.body_physx_view
        pose = view.get_transforms().view(-1, self.num_bodies, 7).index_select(1, self._feet)
        twist = view.get_velocities().view(-1, self.num_bodies, 6).index_select(1, self._feet)
        # PhysX stores xyzw. Rotate the center offset, then go down one radius in world axes.
        arm_w = quat_apply(pose[..., 3:].roll(1, dims=-1), self._center_offset_b)
        arm_w[..., 2] -= self.cfg.foot_radius
        velocity_z = twist[..., 2] + torch.linalg.cross(twist[..., 3:], arm_w)[..., 2]
        return pose[..., :3] + arm_w, velocity_z

    def _ground_below(self, sole_w: torch.Tensor) -> torch.Tensor:
        """Height of the terrain below each foot. A ray that hits nothing reports the sole itself."""
        hits = raycast_mesh(sole_w + self._ray_offset, self._ray_directions, mesh=self._ground)[0][..., 2]
        return torch.where(torch.isfinite(hits), hits, sole_w[..., 2])

    def update(self, dt: float, force_recompute: bool = False):
        # Called once per physics step, even though the policy runs at a lower rate.
        super().update(dt, force_recompute)
        touching = self._data.current_contact_time.index_select(1, self._feet) > 0
        force = self._data.net_forces_w.index_select(1, self._feet)[..., 2].clamp_min(0.0)
        sole_w, velocity_z = self._sole_motion()
        self._advance(touching, sole_w[..., 2], velocity_z, self._ground_below(sole_w), force, dt)

    def _advance(self, touching, sole_z, velocity_z, ground_z, force, dt):
        # A foot on the edge of a step is supported although its center ray may hit the tread below.
        ground_z = torch.where(touching, sole_z, ground_z)
        self.step_age += dt
        # The drop from the spawn height is not a step.
        landed = touching & ~self.in_contact & self._seen_ground
        step = landed & (self._air_time >= self.cfg.min_air_time)
        # A bounce is not a step. It only counts if it hits the ground harder than the step before it.
        bounce = torch.where(landed, torch.maximum(self.landing_speed, self._down_speed), self.landing_speed)
        self.landing_speed = torch.where(step, self._down_speed, bounce)
        clearance = (self._peak_sole - torch.maximum(self._peak_ground, ground_z)).clamp_min(0.0)
        self.swing_height = torch.where(step, clearance, self.swing_height)
        self.step_age = torch.where(step, 0.0, self.step_age)
        # Peak force of the first ticks after touchdown. The load carried later in the stance does not count.
        self._contact_ticks = torch.where(landed, 0, self._contact_ticks + 1)
        impact = torch.where(
            self._contact_ticks < self._impact_ticks, torch.maximum(self.impact_force, force), self.impact_force
        )
        self.impact_force = torch.where(step, force, impact)

        self._seen_ground |= touching
        airborne = ~touching & self._seen_ground
        self._air_time = torch.where(airborne, self._air_time + dt, 0.0)
        # Both peaks restart at the point of support, so the ground at lift-off counts too.
        self._peak_sole = torch.where(airborne, torch.maximum(self._peak_sole, sole_z), sole_z)
        self._peak_ground = torch.where(airborne, torch.maximum(self._peak_ground, ground_z), ground_z)
        self._down_speed = (-velocity_z).clamp_min(0.0)

        self.in_contact = touching
        self.velocity_z = velocity_z
        self.ground_z = ground_z
        self.height = (sole_z - ground_z).clamp_min(0.0)


@configclass
class Go2FootSensorCfg(ContactSensorCfg):
    class_type: type = Go2FootSensor

    ground_prim_path: str = "/World/ground"
    """Terrain hit by the foot rays."""
    foot_radius: float = 0.022
    min_air_time: float = 0.10
    """Shorter flights are bounces, not steps [s]."""
    impact_window: float = 0.030
    """Time after touchdown in which the peak contact force is taken [s]."""
