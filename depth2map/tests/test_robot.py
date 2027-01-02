"""The motion of the base from the feet that stand."""

import pytest
import torch

from depth2map.robot import DEFAULT_JOINT_POS, FOOT_RADIUS, feet_in_base, velocity_from_feet

STAND = torch.tensor(DEFAULT_JOINT_POS)
DOWN = torch.tensor([0.0, 0.0, -1.0])


def walk(velocity, turning, steps=20, dt=0.02):
    """Joint angles (T, 12) of a robot whose base moves evenly while all feet roll on flat ground without slipping."""
    velocity, feet = torch.tensor(velocity), feet_in_base(STAND)
    q, place, yaw, rows = STAND.clone(), torch.zeros(3), torch.tensor(0.0), [STAND]
    for _ in range(steps):
        middle = yaw + 0.5 * turning * dt
        turned = torch.stack((middle.cos() * velocity[0] - middle.sin() * velocity[1],
                              middle.sin() * velocity[0] + middle.cos() * velocity[1], velocity[2]))  # fmt: skip
        place, yaw, old = place + turned * dt, yaw + turning * dt, q
        for _ in range(8):  # Newton: the feet have to be where they have rolled to
            pitch, roll = (q - old)[4:8] + (q - old)[8:], (q - old)[:4]
            forward = torch.stack((middle.cos(), middle.sin(), torch.tensor(0.0)))
            left = torch.stack((-middle.sin(), middle.cos(), torch.tensor(0.0)))
            rolled = feet + FOOT_RADIUS * (pitch[:, None] * forward - roll[:, None] * left)
            back = torch.stack((torch.stack((yaw.cos(), yaw.sin(), torch.tensor(0.0))),
                                torch.stack((-yaw.sin(), yaw.cos(), torch.tensor(0.0))), torch.tensor([0.0, 0.0, 1.0])))  # fmt: skip
            error = feet_in_base(q) - (rolled - place) @ back.T
            slope = torch.autograd.functional.jacobian(feet_in_base, q).view(12, 12)
            q = q - torch.linalg.solve(slope, error.flatten())
        feet = rolled
        rows.append(q)
    return torch.stack(rows)


@pytest.mark.parametrize("velocity, turning", [((0.6, 0.0, 0.0), 0.0), ((0.3, -0.2, 0.05), 0.0), ((0.4, 0.1, 0.0), 0.8)])
def test_velocity_from_feet_that_stand(velocity, turning):
    q = walk(velocity, turning)
    spin = torch.tensor([0.0, 0.0, turning]).expand(20, 3)
    stands, guess = torch.ones(20, 4), torch.tensor(velocity) + 0.05
    told = velocity_from_feet(q[1:], spin, DOWN.expand(20, 3), stands, guess, q[:-1], spin, stands)
    assert (told - torch.tensor(velocity)).abs().max() < 0.005


def test_only_feet_that_stand_count():
    q = walk((0.6, 0.0, 0.0), 0.0)[:2]
    last, now = q.unbind()
    spin, guess, truth = torch.zeros(3), torch.tensor([0.5, 0.0, 0.0]), torch.tensor([0.6, 0.0, 0.0])
    now = now.clone()
    now[4] += 0.05  # the front left foot swings forward
    swing, all_four = torch.tensor([0.0, 1.0, 1.0, 1.0]), torch.ones(4)
    told = velocity_from_feet(now, spin, DOWN, swing, guess, last, spin, all_four)
    assert (told - truth).abs().max() < 0.005
    # It is also noticed by its speed if the contact is wrong, and without any foot the guess stays.
    assert (velocity_from_feet(now, spin, DOWN, all_four, guess, last, spin, all_four) - truth).abs().max() < 0.005
    assert torch.equal(velocity_from_feet(now, spin, DOWN, torch.zeros(4), guess, last, spin, all_four), guess)
