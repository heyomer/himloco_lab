"""Tests of the map encoder and the footholds of p01."""

import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from depth2map.footholds import (  # noqa: E402
    STATE,
    SUMMARY,
    MapEncoder,
    confidence,
    edge_distance,
    landing_labels,
    load_estimator,
    next_landings,
    steppable_cells,
    steppable_ground,
)
from depth2map.pretraining import MapPretrainer, imperfect_map  # noqa: E402
from test_estimators import Standing  # noqa: E402


@pytest.fixture(autouse=True)
def seed():
    torch.manual_seed(0)


def stairs(xy, tread=0.3, rise=0.15):
    return torch.floor(xy[..., 0] / tread) * rise


class TestLabels:
    def test_ground_near_an_edge_or_on_a_steep_slope_is_not_steppable(self):
        x = torch.tensor([0.15, 0.05, 0.03, 0.27, 0.295, 0.31, 0.35])
        xy = torch.stack((x, torch.zeros(7)), dim=-1).unsqueeze(0)
        assert steppable_ground(stairs, xy)[0].tolist() == [True, True, False, False, False, False, True]
        for slope, ok in ((0.5, True), (0.9, False)):
            assert steppable_ground(lambda p, k=slope: k * p[..., 0], xy).all().item() is ok or not ok
            assert steppable_ground(lambda p, k=slope: k * p[..., 0], xy).any().item() is ok

    def test_the_floor_of_a_hole_is_not_steppable(self):
        points = MapEncoder().points
        for width in (0.1, 0.2, 0.3, 0.4):
            def gap(p, w=width):
                return torch.where((p[..., 0] - 0.1).abs() < w / 2, -0.6, 0.0)

            for whole_map in (False, True):
                good = steppable_ground(gap, points[None], whole_map=whole_map)[0]
                assert not good[gap(points) < -0.3].any()
                assert good[(points[:, 0] - 0.1).abs() > width / 2 + 0.05].all()
            assert not steppable_cells(gap(points)[None], 21, 33)[0][gap(points) < -0.3].any()

        # Between stepping stones, also where the channels cross.
        def stones(p):
            return torch.where(((p + 0.2) % 0.4 < 0.22).all(-1), 0.0, -0.6)

        assert not steppable_ground(stones, points[None])[0][stones(points) < -0.3].any()
        assert not steppable_cells(stones(points)[None], 21, 33)[0].view(21, 33)[4:-4, 4:-4][stones(points).view(21, 33)[4:-4, 4:-4] < -0.3].any()

    def test_low_ground_is_still_steppable(self):
        xy = torch.tensor([[0.0, 0.0], [0.1, 0.0]])[None]
        # A valley between two stairs, a wide pit, and the lower side of a high platform.
        valley = lambda p: torch.floor(p[..., 0].sub(0.05).abs().add(0.15) / 0.3) * 0.2  # noqa: E731
        pit = lambda p: torch.where(p.abs().amax(-1) < 0.5, -0.6, 0.0)  # noqa: E731
        platform = lambda p: torch.where(p[..., 0] > 0.2, 0.6, 0.0)  # noqa: E731
        for ground in (valley, pit, platform):
            assert steppable_ground(ground, xy).all()

    def test_next_landing(self):
        # 1 is contact. The bounce of one step is not a landing, and a reset hides what follows.
        line = torch.tensor([1, 1, 0, 0, 0, 1, 0, 1, 1, 0, 0, 0, 0, 1, 1.0])
        started = torch.zeros(15, 1, dtype=torch.bool)
        contact = line.view(-1, 1, 1).repeat(1, 1, 4)
        assert next_landings(contact, started)[:, 0, 0].tolist() == [5] * 5 + [13] * 8 + [-1, -1]
        started[8] = True
        assert next_landings(contact, started)[:, 0, 0].tolist() == [5] * 5 + [-1] * 3 + [13] * 5 + [-1, -1]

    def test_edge_distance(self):
        x = torch.tensor([0.15, 0.24, 0.27, 0.28, 0.31, 0.36, 0.38])
        xy = torch.stack((x, torch.zeros(7)), dim=-1).unsqueeze(0)
        expected = torch.tensor([0.125, 0.075, 0.05, 0.025, 0.025, 0.075, 0.1])
        assert torch.allclose(edge_distance(stairs, xy)[0], expected)

    def test_steppable_cells_follow_the_rule_for_the_ground(self):
        points = MapEncoder().points
        height = stairs(points + torch.tensor([0.012, 0.0]))
        cells = steppable_cells(height.unsqueeze(0), 21, 33)[0].view(21, 33)
        step = height.view(21, 33).diff(dim=1).abs() > 0.03
        expected = torch.ones(21, 33, dtype=torch.bool)
        expected[:, 1:] &= ~step
        expected[:, :-1] &= ~step
        assert torch.equal(cells, expected)

    def test_landing_labels_in_a_turned_frame(self):
        t = 8
        contact = torch.zeros(t, 1, 4)
        contact[6] = 1.0
        soles = torch.zeros(t, 1, 4, 2)
        soles[6, 0, :, 1] = 1.0
        base, quarter = torch.zeros(t, 1, 2), torch.ones(t, 1)
        base[2] = torch.tensor([0.0, 0.4])
        landing, left, known = landing_labels(contact, torch.zeros(t, 1, dtype=torch.bool), soles, base, 0.0 * quarter, quarter)
        assert torch.allclose(landing[2, 0, 0], torch.tensor([0.6, 0.0])) and left[2, 0, 0] == 4
        assert known[:6].all() and not known[6:].any()


class TestEncoder:
    def test_shapes_and_borders(self):
        net = MapEncoder()
        height = torch.full((3, 693), -0.349)
        summary, steppable, (position, deviation, time) = net(height, torch.ones(3, 693), torch.randn(3, STATE))
        assert summary.shape == (3, SUMMARY) and steppable.shape == (3, 693) and position.shape == (3, 4, 2)
        assert (deviation > 0.009).all() and (deviation < 0.31).all() and ((time > 0) & (time < 1)).all()
        assert net.foot_values(height, steppable, (position, deviation, time)).shape == (3, 4, 8)

    def test_the_best_point_is_steppable_and_in_reach(self):
        net = MapEncoder()
        x, y = net.points.unbind(-1)
        height = -0.349 + 0.2 * (x > 0.2)
        steppable = torch.where((x - 0.2).abs() < 0.08, -5.0, 5.0)
        position = net.nominal.clone().unsqueeze(0)
        position[0, 0] = torch.tensor([0.2, 0.14])  # on the edge
        position[0, 1] = torch.tensor([0.5, -0.14])  # fine
        position[0, 2] = torch.tensor([-2.0, 0.0])  # outside of the map
        values = net.foot_values(height[None], steppable[None], (position, torch.full((1, 4), 0.02), torch.full((1, 4), 0.5)))[0]
        assert values[0, 4] < 0.1 and values[1, 4] > 0.9
        target = position[0] + values[:, 5:7] * 0.15
        assert abs(target[0, 0] - 0.2) >= 0.079 and values[0, 5:7].norm() <= 1.01
        assert values[1, 5:7].norm() < 0.3  # at most half a cell away
        assert values[2, 5:].abs().sum() == 0.0
        expected = (0.2 if target[0, 0] > 0.2 else 0.0) / 0.3
        assert values[0, 7].item() == pytest.approx(expected, abs=1e-4)

    def test_surroundings_of_the_feet(self):
        net = MapEncoder()
        height = -0.3 + 0.2 * net.points[:, 0]
        soles = torch.cat((net.nominal, torch.full((4, 1), -0.3)), dim=-1).unsqueeze(0)
        around = net.foot_surroundings(height[None], soles)[0]
        assert around.shape == (4, 9)
        assert torch.allclose(around[:, 4], 0.2 * net.nominal[:, 0] / 0.3, atol=1e-3)
        assert torch.allclose(around[:, 7] - around[:, 1], torch.tensor(0.02 / 0.3), atol=1e-3)

    def test_a_missing_map_is_flat_and_not_confident(self):
        truth = torch.rand(200, 693) - 0.6
        height, variance = imperfect_map(truth, 21, 33, missing=0.5)
        gone = confidence(variance).max(1).values < 0.01
        assert 0.35 < gone.float().mean() < 0.65 and (height[gone] == -0.349).all()
        # The error is as large as the map says.
        error = ((height - truth)[~gone].pow(2) / variance[~gone]).mean().sqrt()
        assert 0.5 < error < 1.2


class TestTraining:
    def test_estimator_from_a_checkpoint(self, tmp_path):
        net = torch.nn.Sequential(torch.nn.Linear(270, 8), torch.nn.ELU(), torch.nn.Linear(8, 31))
        weights = {f"estimator.encoder.{k}": v for k, v in net.state_dict().items()}
        weights |= {"estimator.target.0.weight": torch.zeros(3, 3), "estimator.proto.weight": torch.zeros(2, 2), "actor.0.bias": torch.zeros(2)}
        torch.save({"model_state_dict": weights}, tmp_path / "model.pt")
        x = torch.randn(2, 270)
        assert torch.equal(load_estimator(tmp_path / "model.pt", "cpu")(x), net(x))

    def test_landings_of_a_robot_that_walks_straight(self):
        """The feet step in place in the base frame, so in the world the landing lies ahead by speed times time."""

        class Walking(Standing):
            time = 0

            def step(self):
                out = super().step()
                t, self.time = self.time, self.time + 1
                out["obs"][:, 0] = 0.5
                out["position"] = out["position"].clone()
                out["position"][:, 1] = 0.01 * t
                out["yaw"] = torch.full((self.num_envs,), torch.pi / 2)
                out["state"][:, 7:11] = float(t % 20 < 10)
                return out

        trainer = MapPretrainer(Walking(4), torch.nn.Linear(270, 31))
        batch = trainer.rollout(60)
        first = batch["landing"][:4]  # at t = 0 the next landing is at t = 20
        assert batch["known"][:4].all() and torch.allclose(batch["time"][:4], torch.tensor(20 / 50))
        assert torch.allclose(first, trainer.net.nominal + torch.tensor([0.2, 0.0]), atol=2e-3)
        assert batch["steppable"].all() and batch["safe"].all()
        before = trainer.evaluate(batch)["landing/error cm"]
        for _ in range(30):
            trainer.train_step(batch, 2)
        assert trainer.evaluate(batch)["landing/error cm"] < 0.6 * before
