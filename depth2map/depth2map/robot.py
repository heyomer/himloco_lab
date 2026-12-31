"""Leg kinematics of the Go2, so that the networks know where the feet are. Joints in the order of Isaac Lab."""

import torch

DEFAULT_JOINT_POS = (0.0,) * 4 + (0.72,) * 4 + (-1.4,) * 4
"""FL, FR, RL, RR hip, then the four thighs, then the four calves, as in the h01 task."""
HIP_X, HIP_Y, HIP_LENGTH, LEG_LENGTH, FOOT_RADIUS = 0.1934, 0.0465, 0.0955, 0.213, 0.022


def feet_in_base(joint_pos: torch.Tensor) -> torch.Tensor:
    """Centres (..., 4, 3) of the spherical feet in the base frame, from joint angles (..., 12)."""
    hip, thigh, calf = joint_pos.unflatten(-1, (3, 4)).unbind(-2)
    front = hip.new_tensor((1.0, 1.0, -1.0, -1.0))
    left = hip.new_tensor((1.0, -1.0, 1.0, -1.0))
    x = -LEG_LENGTH * (thigh.sin() + (thigh + calf).sin())
    z = -LEG_LENGTH * (thigh.cos() + (thigh + calf).cos())
    y = left * HIP_LENGTH
    return torch.stack(
        (front * HIP_X + x, left * HIP_Y + hip.cos() * y - hip.sin() * z, hip.sin() * y + hip.cos() * z), dim=-1
    )


def soles_from_gravity(feet: torch.Tensor, gravity: torch.Tensor) -> torch.Tensor:
    """Lowest points (..., 4, 3) of the feet in the heading frame (z up, x along the heading), from their centres in the
    base frame and the measured gravity direction (..., 3) in the base frame."""
    up = -gravity / gravity.norm(dim=-1, keepdim=True).clamp_min(1e-6)
    forward = torch.zeros_like(up)
    forward[..., 0] = 1.0
    x = forward - up[..., :1] * up
    x = x / x.norm(dim=-1, keepdim=True).clamp_min(1e-6)
    y = torch.linalg.cross(up, x)
    out = feet @ torch.stack((x, y, up), dim=-1)
    return out - out.new_tensor((0.0, 0.0, FOOT_RADIUS))


def roll_pitch_yaw(quat: torch.Tensor):
    """Angles (B,) of rotations Rz(yaw) Ry(pitch) Rx(roll), from quaternions (B, 4) in the order w, x, y, z."""
    w, x, y, z = quat.unbind(-1)
    roll = torch.atan2(2.0 * (w * x + y * z), 1.0 - 2.0 * (x * x + y * y))
    pitch = torch.asin((2.0 * (w * y - z * x)).clamp(-1.0, 1.0))
    yaw = torch.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))
    return roll, pitch, yaw
