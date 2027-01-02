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


def velocity_from_feet(joint_pos, turning, gravity, contact, guess, last_joint_pos, last_turning, last_contact,
                       dt: float = 0.02) -> torch.Tensor:  # fmt: skip
    """Velocity (..., 3) of the base in its own frame since the last step, from the feet that stay on the ground and roll on
    it without slipping.

    It takes the change of the joint angles (..., 12) and not their measured speed: errors of the angles cancel out from step
    to step, those of the speed add up. ``turning`` (..., 3) is the gyroscope [rad/s], ``contact`` (..., 4) the probability
    that a foot stands. ``guess`` (..., 3) is another estimate, which counts when no foot stands and tells which feet slip."""
    feet, last_feet = feet_in_base(joint_pos), feet_in_base(last_joint_pos)
    middle, spin = 0.5 * (feet + last_feet), (0.5 * (turning + last_turning)).unsqueeze(-2).expand_as(feet)
    change = (joint_pos - last_joint_pos) / dt
    hip, hip_speed = 0.5 * (joint_pos + last_joint_pos)[..., :4], change[..., :4]
    pitch_speed = change[..., 4:8] + change[..., 8:]
    shin = spin + torch.stack((hip_speed, pitch_speed * hip.cos(), pitch_speed * hip.sin()), dim=-1)
    down = gravity / gravity.norm(dim=-1, keepdim=True).clamp_min(1e-6)
    lever = (FOOT_RADIUS * down).unsqueeze(-2).expand_as(feet)
    each = -((feet - last_feet) / dt + torch.linalg.cross(spin, middle) + torch.linalg.cross(shin, lever))
    slip = (each - guess.unsqueeze(-2)).norm(dim=-1)
    weight = (torch.minimum(contact, last_contact) - 0.5).clamp_min(0.0) ** 2 * torch.exp(-((slip / 0.3) ** 2))
    total = weight.sum(-1, keepdim=True)
    share = (total / 0.05).clamp(max=1.0)
    return share * (weight.unsqueeze(-1) * each).sum(-2) / total.clamp_min(1e-6) + (1.0 - share) * guess


def roll_pitch_yaw(quat: torch.Tensor):
    """Angles (B,) of rotations Rz(yaw) Ry(pitch) Rx(roll), from quaternions (B, 4) in the order w, x, y, z."""
    w, x, y, z = quat.unbind(-1)
    roll = torch.atan2(2.0 * (w * x + y * z), 1.0 - 2.0 * (x * x + y * y))
    pitch = torch.asin((2.0 * (w * y - z * x)).clamp(-1.0, 1.0))
    yaw = torch.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))
    return roll, pitch, yaw
