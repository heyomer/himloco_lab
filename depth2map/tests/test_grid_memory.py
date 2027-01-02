"""The memory of the camera as a grid on the ground."""

import pytest
import torch

from depth2map.config import Config
from depth2map.estimators import TerrainEstimator, query_points
from depth2map.geometry import cell_centres
from depth2map.grid_memory import GridMemory, body_motion, compose
from depth2map.model import CENTRE, SCALE


def ground(xy):
    """Flat ground with a hole across the way and a step."""
    x = xy[..., 0]
    z = torch.where((x > 0.9) & (x < 1.2), -0.6, 0.0)
    return torch.where(x > 1.6, 0.12, z)


def image(pose, height=0.349):
    """What the network of m01 would give for a perfect image at a pose (4,) on this ground."""
    cfg = Config().grid
    cells, (x, y, z, yaw) = cell_centres(cfg, "cpu"), pose
    world = torch.stack((x + yaw.cos() * cells[..., 0] - yaw.sin() * cells[..., 1],
                         y + yaw.sin() * cells[..., 0] + yaw.cos() * cells[..., 1]), -1)  # fmt: skip
    h = ground(world) - height - z
    return torch.stack(((h - CENTRE) / SCALE, torch.full_like(h, -9.0 / 4.0 + 1.5), torch.ones_like(h)))


def walk(steps, velocity, turning):
    """Moves (T, 1, 4) and the poses that they lead to, from the pose before the first step."""
    moves = torch.tensor([*velocity, turning]) * 0.02
    moves = moves.expand(steps, 1, 4).clone()
    poses, pose = [], torch.zeros(1, 4)
    for move in moves:
        pose = compose(pose, move)
        poses.append(pose)
    return moves, torch.stack(poses)[:, 0]


@pytest.fixture
def memory():
    torch.manual_seed(0)
    return GridMemory(Config().grid).eval()


def test_body_motion_follows_the_heading():
    # Nose down by 0.3 rad: forward in the base frame goes ahead and down.
    gravity = torch.tensor([[torch.tensor(0.3).sin(), 0.0, -torch.tensor(0.3).cos()]])
    move = body_motion(torch.tensor([[1.0, 0.0, 0.0]]), torch.tensor([[0.0, 0.0, 1.0]]), gravity, dt=1.0)[0]
    assert move.tolist() == pytest.approx([0.9553, 0.0, -0.2955, 0.9553], abs=1e-3)


@pytest.mark.parametrize("delay", [1, 4])
@pytest.mark.parametrize("turning", [0.0, 0.4])
def test_remembers_what_it_has_seen(memory, delay, turning):
    steps, points = 100, query_points(Config().query, "cpu")
    moves, poses = walk(steps, (0.8, 0.1, 0.05), turning)
    taken = torch.arange(4, steps - delay, 5)
    images = torch.stack([image(poses[t]) for t in taken])
    zero = torch.zeros(len(taken), dtype=torch.long)
    started = torch.zeros(steps, 1, dtype=torch.bool)
    with torch.no_grad():
        height, _, _ = memory(images, taken + delay, zero, zero + delay, moves, torch.zeros(steps, 1, 9), started,
                              memory.start(1, "cpu"), points)  # fmt: skip
    x, y, z, yaw = poses[-1]
    world = torch.stack((x + yaw.cos() * points[:, 0] - yaw.sin() * points[:, 1],
                         y + yaw.sin() * points[:, 0] + yaw.cos() * points[:, 1]), -1)  # fmt: skip
    error = (height[-1, 0] - (ground(world) - 0.349 - z)).abs()
    # Next to an edge a point may belong to either side of it.
    clear = torch.stack([(world[:, 0] - e).abs() for e in (0.9, 1.2, 1.6)]).amin(0) > 0.08
    assert ((world[:, 0] > 0.9) & (world[:, 0] < 1.2) & clear).any()
    assert error[clear].max() < 0.03


def test_long_walk_keeps_the_robot_on_the_grid(memory):
    moves, poses = walk(500, (1.0, 0.0, 0.0), 0.0)
    taken = torch.arange(4, 495, 5)
    zero = torch.zeros(len(taken), dtype=torch.long)
    with torch.no_grad():
        _, _, (known, middle, _) = memory(
            torch.stack([image(poses[t]) for t in taken]), taken + 2, zero, zero + 2, moves, torch.zeros(500, 1, 9),
            torch.zeros(500, 1, dtype=torch.bool), memory.start(1, "cpu"), query_points(Config().query, "cpu"),
        )  # fmt: skip
    assert abs(middle[0, 0].item() - 10.0) < 0.2 and torch.isfinite(known).all()


def test_sequence_in_parts_and_restart():
    torch.manual_seed(1)
    net = TerrainEstimator(grid_memory=True).eval()
    net.blind_state[-1].bias.data[7:11] = 4.0  # all feet stand, so the motion comes from them
    obs = 0.1 * torch.randn(12, 2, 45)
    obs[..., 6:9] = torch.tensor([0.0, 0.0, -1.0])
    started = torch.zeros(12, 2, dtype=torch.bool)
    images, step, env, delay = torch.randn(3, 3, 48, 32), torch.tensor([2, 7, 9]), torch.tensor([0, 1, 0]), torch.tensor([1, 3, 2])

    def run(a, b, memory):
        now = (step >= a) & (step < b)
        return net(obs[a:b], started[a:b], images[now], step[now] - a, env[now], memory, delay[now])

    with torch.no_grad():
        whole, _ = run(0, 12, net.start(2, "cpu"))
        first, memory = run(0, 8, net.start(2, "cpu"))
        second, _ = run(8, 12, memory)
        for k in ("height", "trust", "camera"):
            assert torch.allclose(torch.cat((first[k], second[k])), whole[k], atol=1e-5)
        # After a restart nothing of the first part is left.
        started[8] = True
        again, _ = run(8, 12, memory)
        fresh, _ = run(8, 12, net.start(2, "cpu"))
        assert torch.allclose(again["height"], fresh["height"], atol=1e-5)
        assert not torch.allclose(again["height"], second["height"], atol=1e-3)


def test_grid_memory_learns_from_a_gradient():
    net = TerrainEstimator(grid_memory=True)
    obs = torch.zeros(6, 2, 45)
    obs[..., 8] = -1.0
    out, _ = net(obs, torch.zeros(6, 2, dtype=torch.bool), torch.randn(2, 3, 48, 32), torch.tensor([1, 3]), torch.tensor([0, 1]),
                 net.start(2, "cpu"), torch.tensor([1, 2]))  # fmt: skip
    (out["camera"].square().mean() + out["camera_log_variance"].mean()).backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in net.camera_grid.parameters())
