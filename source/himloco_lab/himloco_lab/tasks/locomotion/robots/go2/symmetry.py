"""Left-right symmetry of the Go2 for the PPO and estimator updates.

A mirrored sample is the same motion seen in a mirror along the sagittal plane of the base: left and right legs are
swapped and the lateral quantities change sign. Same method as rsl_rl_symmetry.py of basic-locomotion-isaaclab
(https://github.com/iit-DLSLab/basic-locomotion-isaaclab, BSD-3-Clause, (c) 2025 DLS Lab, Istituto Italiano di
Tecnologia), extended by the height scan and the foot terms of the critic.
"""

from __future__ import annotations

import torch

MIRROR_LEG = {"FL": "FR", "FR": "FL", "RL": "RR", "RR": "RL"}

# Each mirror is (permutation, sign): mirrored = value[permutation] * sign
VECTOR = ([0, 1, 2], [1.0, -1.0, 1.0])
ANGULAR_VELOCITY = ([0, 1, 2], [-1.0, 1.0, -1.0])
VELOCITY_COMMAND = ([0, 1, 2], [1.0, -1.0, -1.0])  # vx, vy, yaw rate
FEET = ([1, 0, 3, 2], [1.0] * 4)  # FL, FR, RL, RR


def _joints(names: list[str]) -> tuple[list[int], list[float]]:
    """Swap the left and right legs. The hip joints also change sign."""
    mirrored = [MIRROR_LEG[name[:2]] + name[2:] for name in names]
    return [names.index(name) for name in mirrored], [-1.0 if "_hip_" in name else 1.0 for name in names]


def _height_scan(ray_starts: torch.Tensor) -> tuple[list[int], list[float]]:
    """Swap each ray with the one at the opposite y of the sensor grid."""
    xy = ray_starts[:, :2]
    mirrored = xy * xy.new_tensor([1.0, -1.0])
    # Plain subtraction. torch.cdist uses matrix products, which are too inexact with TF32 on the GPU.
    nearest = (mirrored[:, None] - xy[None]).abs().amax(dim=-1).min(dim=1)
    if nearest.values.max() > 1.0e-3:
        raise ValueError("The height scan is not symmetric about the x axis.")
    return nearest.indices.tolist(), [1.0] * len(xy)


class Go2Mirror:
    """Mirrors actions, policy observations with their history, and critic observations."""

    def __init__(self, env):
        manager = env.observation_manager
        joints = _joints(list(env.scene["robot"].joint_names))
        terms = {
            "velocity_commands": VELOCITY_COMMAND,
            "base_ang_vel": ANGULAR_VELOCITY,
            "projected_gravity": VECTOR,
            "joint_pos_rel": joints,
            "joint_vel_rel": joints,
            "last_action": joints,
            "base_lin_vel": VECTOR,
            "base_external_force": VECTOR,
            "foot_state": FEET,  # height, contact and speed of the four feet
            "last_step": FEET,  # landing speed, impact, height and age of the four feet
            "height_scanner": _height_scan(env.scene.sensors["height_scanner"].ray_starts[0]),
        }
        self._layouts = {"action": self._tensors([joints], env.device)}
        for group, names in manager.active_terms.items():
            pieces = []
            for name, dim in zip(names, manager.group_obs_term_dim[group]):
                if name not in terms:
                    raise KeyError(f"No left-right mirror for the observation '{name}'. Add it to Go2Mirror.")
                pieces += [terms[name]] * (dim[0] // len(terms[name][0]))
            self._layouts[group] = self._tensors(pieces, env.device)

    @staticmethod
    def _tensors(pieces, device) -> tuple[torch.Tensor, torch.Tensor]:
        permutation, sign = [], []
        for piece_permutation, piece_sign in pieces:
            permutation += [len(sign) + i for i in piece_permutation]
            sign += piece_sign
        return torch.tensor(permutation, device=device), torch.tensor(sign, device=device)

    def __call__(self, name: str, value: torch.Tensor) -> torch.Tensor:
        """Mirror a batch of "action", "policy" or "critic" samples. Stacked time steps are mirrored one by one."""
        permutation, sign = self._layouts[name]
        steps = value.view(len(value), -1, len(sign))
        return (steps[..., permutation] * sign).view_as(value)

    def extend(self, name: str, value: torch.Tensor) -> torch.Tensor:
        """The batch followed by its mirror image."""
        return torch.cat((value, self(name, value)), dim=0)
