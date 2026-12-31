"""python -m pytest tests, runs on the CPU."""

import sys
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from depth2map.config import CameraCfg, Config  # noqa: E402
from depth2map.fusion import HeightMap  # noqa: E402
from depth2map.geometry import cell_centres, depth_to_points, points_to_grid, rotation  # noqa: E402
from depth2map.mapper import Mapper, load_checkpoint  # noqa: E402
from depth2map.model import MapNet, map_loss  # noqa: E402
from depth2map.noise import camera_noise  # noqa: E402
from depth2map.raycast import Mesh  # noqa: E402
from depth2map.scene import Scene  # noqa: E402
from depth2map.terrain import TYPES  # noqa: E402

CFG = Config(camera=CameraCfg().decimate(2))


@pytest.fixture(autouse=True)
def seed():
    torch.manual_seed(0)


@pytest.mark.parametrize("kind", list(TYPES))
def test_exact_images_give_the_true_map(kind):
    scene = Scene.random(CFG, 3, 1, "cpu", only=kind)
    position, roll, pitch, yaw = scene.random_poses(64)
    observed = scene.observe(position, roll, pitch, yaw, noisy=False)
    truth = scene.truth(position, yaw)
    seen = observed > CFG.grid.empty
    assert seen.float().mean() > 0.05 and torch.isfinite(truth).all()
    assert (observed - truth)[seen].abs().median() < 0.005
    # An edge can pass through a cell, and its wall is seen too. The measurement then lies between the lowest and the
    # highest ground in the cell.
    shifts = torch.linspace(-0.0199, 0.0199, 9)
    inside = torch.stack([
        scene.truth(position, yaw, scene.cells + torch.stack((x, y))) for x in shifts for y in shifts
    ])
    low, high = inside.amin(0) - 0.01, inside.amax(0) + 0.01
    assert ((observed >= low) & (observed <= high))[seen].float().mean() > 0.98


def test_positive_pitch_lowers_the_nose():
    nose = rotation(torch.zeros(1), torch.full((1,), 0.1), torch.zeros(1))[0] @ torch.tensor([1.0, 0.0, 0.0])
    assert nose[2] < 0


def test_grid_keeps_the_highest_point():
    centre = cell_centres(CFG.grid, "cpu")[10, 5]
    points = torch.tensor([[[*centre, -0.3], [*centre, -0.1], [*centre, 0.4]]])
    grid = points_to_grid(points, torch.tensor([[True, True, False]]), CFG.grid)
    assert grid[0, 10, 5] == pytest.approx(-0.1)
    assert (grid > CFG.grid.empty).sum() == 1


def test_noise_leaves_missing_pixels_missing():
    depth = torch.full((16, 30, 53), 1.0)
    depth[:, :10] = 0.0
    noisy = camera_noise(depth, CFG.camera, CFG.noise)
    assert (noisy[:, :9] == 0).all()
    assert (noisy[:, 12:, 5:] > 0).float().mean() > 0.9


def test_network_starts_from_the_measurement_and_can_be_exported():
    net = MapNet(CFG.grid, (8, 16, 32))
    observed = torch.full((2, 48, 32), CFG.grid.empty)
    observed[:, :20] = -0.2
    height, log_variance = net(observed)
    assert (height[:, :20] - observed[:, :20]).abs().max() < 0.01
    map_loss(height, log_variance, torch.zeros_like(height)).backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in net.parameters())


class TestFusion:
    def staircase(self, x, y):
        return 0.1 * torch.floor(x / 0.3) + 0.02 * torch.floor(y / 0.5)

    def grids(self, position, yaw):
        cells = cell_centres(CFG.grid, "cpu")
        c, s = yaw.cos().view(-1, 1, 1), yaw.sin().view(-1, 1, 1)
        x = c * cells[..., 0] - s * cells[..., 1] + position[:, 0].view(-1, 1, 1)
        y = s * cells[..., 0] + c * cells[..., 1] + position[:, 1].view(-1, 1, 1)
        return self.staircase(x, y) - position[:, 2].view(-1, 1, 1)

    @pytest.mark.parametrize("start", [-7.3, 0.0, 55.0])
    def test_a_walk_rebuilds_the_ground(self, start):
        n = 8
        maps = HeightMap(CFG, n, "cpu")
        yaw = torch.linspace(-3.0, 3.0, n)
        position = torch.tensor([[start, -start, 0.3]]).repeat(n, 1)
        for _ in range(150):
            position[:, 0] += 0.02 * yaw.cos()
            position[:, 1] += 0.02 * yaw.sin()
            maps.update(self.grids(position, yaw), torch.full((n, 48, 32), 1e-4), torch.ones(n, 48, 32, dtype=torch.bool), position, yaw)
        height, variance = maps.query(position, yaw)
        points = maps.query_points
        x = yaw.cos()[:, None] * points[:, 0] - yaw.sin()[:, None] * points[:, 1] + position[:, :1]
        y = yaw.sin()[:, None] * points[:, 0] + yaw.cos()[:, None] * points[:, 1] + position[:, 1:2]
        error = (height + position[:, 2:] - self.staircase(x, y)).abs()
        assert height.shape == (n, len(points)) == (n, 33 * 21) and variance.max() < 0.01
        # A cell of 4 cm cannot place a step better than that.
        assert (error < 0.005).float().mean() > 0.8 and error.max() < 0.15

    def test_starts_flat_and_reset_forgets_one_robot(self):
        maps = HeightMap(CFG, 2, "cpu")
        position, yaw = torch.tensor([[1.0, 2.0, 0.5]] * 2), torch.zeros(2)
        # One image at most halves the variance, so a new cell takes a few images.
        for _ in range(20):
            maps.update(torch.zeros(2, 48, 32), torch.full((2, 48, 32), 1e-4), torch.ones(2, 48, 32, dtype=torch.bool), position, yaw)
        maps.reset(torch.tensor([1]))
        maps.move(position)
        height, _ = maps.query(position, yaw)
        ahead = maps.query_points[:, 0] > 0.35
        assert height[0, ahead].abs().max() < 1e-6
        assert torch.allclose(height[1], torch.tensor(CFG.fusion.start_height))

    def test_uncertain_cells_do_not_replace_certain_ones(self):
        maps = HeightMap(CFG, 1, "cpu")
        position, yaw, flat = torch.zeros(1, 3), torch.zeros(1), torch.full((1, 48, 32), -0.3)
        for _ in range(20):
            maps.update(flat, torch.full_like(flat, 1e-4), flat < 0, position, yaw)
        for _ in range(50):
            maps.update(flat + 0.5, torch.full_like(flat, 0.3), flat < 0, position, yaw)
        ahead = maps.query_points[:, 0] > 0.35
        assert torch.allclose(maps.query(position, yaw)[0][0, ahead], torch.tensor(-0.3))

    def test_a_guess_fills_unknown_cells_but_not_measured_ones(self):
        maps = HeightMap(CFG, 1, "cpu")
        position, yaw, flat = torch.zeros(1, 3), torch.zeros(1), torch.full((1, 48, 32), -0.3)
        left = torch.zeros_like(flat, dtype=torch.bool)
        left[:, :, 16:] = True
        for _ in range(20):
            maps.update(flat, torch.full_like(flat, 1e-4), left, position, yaw)
        for _ in range(60):
            maps.update(flat + 0.2, torch.full_like(flat, 1e-4), torch.zeros_like(left), position, yaw)
        height = maps.query(position, yaw)[0][0]
        x, y = maps.query_points.unbind(-1)
        assert torch.allclose(height[(x > 0.35) & (y > 0.05)], torch.tensor(-0.3))
        assert torch.allclose(height[(x > 0.35) & (y < -0.05)], torch.tensor(-0.1))

    def test_an_uncertain_cell_takes_the_height_of_its_certain_neighbours(self):
        maps = HeightMap(CFG, 1, "cpu")
        position, yaw = torch.zeros(1, 3), torch.zeros(1)
        maps.move(position)
        maps.height[:], maps.variance[:] = -0.3, 1e-3
        point = torch.tensor([[0.5, 0.1]])
        cell = torch.remainder(torch.floor(point[0] / CFG.fusion.resolution).long(), CFG.fusion.size)
        maps.height[0, cell[0], cell[1]] = 0.4
        assert maps.query(position, yaw, point)[0].item() == pytest.approx(0.4)
        maps.variance[0, cell[0], cell[1]] = 0.1
        assert maps.query(position, yaw, point)[0].item() == pytest.approx(-0.3)
        outside = maps.query(position, yaw, torch.tensor([[9.0, 0.0]]))
        assert outside[0].item() == pytest.approx(CFG.fusion.start_height)
        assert outside[1].item() == CFG.fusion.start_variance

    def test_a_changed_ground_is_learned_again(self):
        maps = HeightMap(CFG, 1, "cpu")
        position, yaw, flat = torch.zeros(1, 3), torch.zeros(1), torch.full((1, 48, 32), -0.3)
        for _ in range(20):
            maps.update(flat, torch.full_like(flat, 1e-4), flat < 0, position, yaw)
        for _ in range(20):
            maps.update(flat + 0.2, torch.full_like(flat, 1e-4), flat < 0, position, yaw)
        ahead = maps.query_points[:, 0] > 0.35
        assert torch.allclose(maps.query(position, yaw)[0][0, ahead], torch.tensor(-0.1))


def test_many_robots_give_the_same_map_as_one():
    scene = Scene.random(CFG, 3, 2, "cpu", only="stairs")
    pose = scene.random_poses(4)
    depth = scene.render(*pose)
    together = Mapper(None, CFG, 4, "cpu")
    # The fusion draws random numbers, so compare the maps once they have settled.
    for _ in range(20):
        together.update(depth, *pose)
    for i in range(4):
        single = Mapper(None, CFG, 1, "cpu")
        for _ in range(20):
            single.update(depth[i : i + 1], *(p[i : i + 1] for p in pose))
        a, b = together.query(pose[0], pose[3])[0][i], single.query(pose[0][i : i + 1], pose[3][i : i + 1])[0][0]
        assert (a - b).abs().quantile(0.95) < 0.02


def test_mesh_height():
    vertices = np.array([[0, 0, 1], [1, 0, 1], [0, 1, 1]], np.float32)
    mesh = Mesh(vertices, np.array([[0, 1, 2]], np.int32), "cpu")
    assert mesh.height(torch.tensor([[0.2, 0.2]])).item() == pytest.approx(1.0)


def test_known_camera_tilt_keeps_the_map_true():
    scene = Scene.random(CFG, 3, 1, "cpu", only="stairs")
    pose = scene.random_poses(64)
    truth = scene.truth(pose[0], pose[3])
    tilt = CFG.camera.pitch + torch.linspace(-1.0, 1.0, 64) * CFG.noise.pitch_range
    observed = scene.observe(*pose, noisy=False, camera_pitch=tilt)
    seen = observed > CFG.grid.empty
    assert (observed - truth)[seen].abs().median() < 0.005
    # The images themselves differ, and forgetting the tilt in the projection ruins the map.
    assert not torch.equal(seen, scene.observe(*pose, noisy=False) > CFG.grid.empty)
    depth = scene.render(*pose, camera_pitch=tilt)
    wrong = points_to_grid(*depth_to_points(depth, scene.rays, pose[1], pose[2], CFG.camera), CFG.grid)
    seen = wrong > CFG.grid.empty
    assert (wrong - truth)[seen].abs().median() > 0.01


def test_training_images_vary_the_camera_tilt(monkeypatch):
    scene, used = Scene.random(CFG, 2, 1, "cpu", only="flat"), []
    render = scene.render
    monkeypatch.setattr(scene, "render", lambda *a, **k: used.append(a[6]) or render(*a, **k))
    scene.sample(512)
    change = torch.rad2deg(used[0] - CFG.camera.pitch)
    assert -5.0 <= change.min() < -4.5 and 4.5 < change.max() <= 5.0


def test_measured_tilt_can_be_set_after_the_training(tmp_path):
    net = MapNet(CFG.grid, (8, 16, 24))
    torch.save({"model": net.state_dict(), "channels": (8, 16, 24), "config": asdict(CFG)}, tmp_path / "model.pt")
    assert load_checkpoint(tmp_path / "model.pt", "cpu")[1].camera.pitch == pytest.approx(CFG.camera.pitch)
    assert load_checkpoint(tmp_path / "model.pt", "cpu", pitch=0.45)[1].camera.pitch == pytest.approx(0.45)
