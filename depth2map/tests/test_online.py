"""The map of one robot, step by step as scripts/run_map.py makes it."""

from dataclasses import asdict

import pytest
import torch

from depth2map.config import Config
from depth2map.estimators import TerrainEstimator, prepare_images
from depth2map.geometry import depth_to_points, pixel_rays, points_to_grid, rotation
from depth2map.model import MapNet
from depth2map.online import FusedMap, LearnedMap, tilt_from_gravity

BASE_HEIGHT = 0.33


@pytest.fixture
def checkpoint(tmp_path):
    torch.manual_seed(0)
    cfg = Config()
    map_net, net = MapNet(cfg.grid), TerrainEstimator(cfg.query, cfg.grid)
    path = tmp_path / "model.pt"
    state = {"model": net.state_dict(), "map_net": map_net.state_dict(), "channels": map_net.channels, "config": asdict(cfg)}
    torch.save(state, path)
    return path, map_net.eval(), net.eval()


def flat_ground(roll=0.0, pitch=0.0):
    """Depth image (60, 106) above flat ground and the direction of gravity in the base frame."""
    camera = Config().camera
    zero = torch.zeros(1)
    base = rotation(zero + roll, zero + pitch, zero)[0]
    rays = pixel_rays(camera, "cpu") @ (base @ rotation(zero, zero + camera.pitch, zero)[0]).T
    start = BASE_HEIGHT + (base @ torch.tensor(camera.position))[2]
    depth = torch.where(rays[..., 2] < -1e-3, start / -rays[..., 2], 0.0)
    return depth, base.T @ torch.tensor([0.0, 0.0, -1.0])


def test_tilt_from_gravity():
    for roll, pitch in ((0.2, -0.3), (-0.4, 0.1)):
        _, gravity = flat_ground(roll, pitch)
        got = tilt_from_gravity(gravity[None])
        assert got[0].item() == pytest.approx(roll, abs=1e-5) and got[1].item() == pytest.approx(pitch, abs=1e-5)


def test_learned_map_is_the_network_of_the_training(checkpoint):
    path, map_net, net = checkpoint
    cfg, robot = Config(), LearnedMap(path)
    obs = 0.1 * torch.randn(8, 45)
    obs[:, 6:9] = torch.tensor([0.0, 0.0, -1.0])
    image, gravity = flat_ground(0.05, -0.1)
    heights = [robot.step(obs[t], *((image, gravity) if t in (2, 7) else ())) for t in range(8)]

    points = depth_to_points(image[None], pixel_rays(cfg.camera, "cpu"), *tilt_from_gravity(gravity[None]), cfg.camera)
    images = prepare_images(map_net, points_to_grid(*points, cfg.grid)).expand(2, -1, -1, -1)
    started = torch.zeros(8, 1, dtype=torch.bool)
    started[0] = True
    with torch.no_grad():
        out, _ = net(obs[:, None], started, images, torch.tensor([2, 7]), torch.zeros(2, dtype=torch.long), net.start(1, "cpu"))
    for t, (height, deviation) in enumerate(heights):
        assert torch.allclose(height, out["height"][t, 0].clamp(-1.0, 0.6), atol=1e-5)
        assert torch.allclose(deviation, out["variance"][t, 0].sqrt(), atol=1e-5)

    first = robot.step(obs[0])[0]
    robot.reset()
    assert torch.allclose(robot.step(obs[0])[0], heights[0][0], atol=1e-6) and not torch.allclose(
        first, heights[0][0], atol=1e-6
    )


def test_fused_map_stays_in_the_world(checkpoint):
    class Measured(torch.nn.Module):
        """Believes every measured cell and nothing else."""

        def forward(self, grid):
            return grid, torch.where(grid > -1.0, -9.0, 2.0)

    robot = FusedMap(checkpoint[0])
    robot.map_net = Measured()
    robot.reset()
    obs, (image, gravity) = torch.zeros(45), flat_ground()
    start = torch.tensor([0.0, 0.0, BASE_HEIGHT])
    for _ in range(20):  # every image can only halve the variance
        robot.step(obs, image, gravity, position=start, yaw=0.0, image_position=start, image_yaw=0.0)
    points = robot.mapper.map.query_points
    # The robot turns round and climbs by 10 cm: what was ahead is behind now, and lower.
    height, deviation = robot.step(obs, position=start + torch.tensor([0.0, 0.0, 0.1]), yaw=torch.pi)
    behind = (points[:, 0] < -0.55) & (points[:, 1].abs() < 0.2)
    known = behind & (deviation < 0.05)
    assert known.sum() > 0.9 * behind.sum() and (height[known] + BASE_HEIGHT + 0.1).abs().max() < 0.01
    assert deviation[points[:, 0] > 0.55].min() > 0.05


def test_wrong_file(tmp_path):
    torch.save({"model": {}}, tmp_path / "m01.pt")
    with pytest.raises(ValueError, match="not a model of m02"):
        LearnedMap(tmp_path / "m01.pt")
