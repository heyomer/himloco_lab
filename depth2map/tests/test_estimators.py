"""Tests of m02: the legs, the camera that is sometimes wrong, and the two estimators with their selector."""

import sys
from dataclasses import replace
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from depth2map.config import Config, GridCfg  # noqa: E402
from depth2map.deception import CLEAN, GRASS, OFF, WATER, DeceptionCfg, DeceptiveCamera  # noqa: E402
from depth2map.estimators import (  # noqa: E402
    NUM_STATE,
    MapSharpener,
    TerrainEstimator,
    estimator_loss,
    prepare_images,
    sharp_loss,
)
from depth2map.fusion_training import ENTRY_WEIGHT, FusionTrainer  # noqa: E402
from depth2map.geometry import rotation  # noqa: E402
from depth2map.model import MapNet  # noqa: E402
from depth2map.raycast import Mesh  # noqa: E402
from depth2map.robot import DEFAULT_JOINT_POS, feet_in_base, roll_pitch_yaw, soles_from_gravity  # noqa: E402

CFG = Config()
QUIET = DeceptionCfg(grass=0.0, water=0.0, fail_rate=0.0, bad_mount=0.0)


@pytest.fixture(autouse=True)
def seed():
    torch.manual_seed(0)


def flat_ground() -> Mesh:
    corners = torch.tensor([[-50.0, -50.0, 0.0], [50.0, -50.0, 0.0], [-50.0, 50.0, 0.0], [50.0, 50.0, 0.0]])
    return Mesh(corners.numpy(), torch.tensor([[0, 1, 3], [0, 3, 2]], dtype=torch.int32).numpy(), "cpu")


class TestRobot:
    def test_default_pose(self):
        feet = feet_in_base(torch.tensor(DEFAULT_JOINT_POS))
        expected = [[0.187, 0.142], [0.187, -0.142], [-0.200, 0.142], [-0.200, -0.142]]
        assert torch.allclose(feet[:, :2], torch.tensor(expected), atol=1e-3)
        assert torch.allclose(feet[:, 2] - 0.022, torch.tensor(-0.349), atol=2e-3)

    def test_angles_and_heading_frame(self):
        roll, pitch, yaw = (torch.empty(50).uniform_(-a, a) for a in (0.6, 0.6, 3.0))
        half = [(a / 2) for a in (roll, pitch, yaw)]
        (cr, cp, cy), (sr, sp, sy) = [h.cos() for h in half], [h.sin() for h in half]
        quat = torch.stack((cr * cp * cy + sr * sp * sy, sr * cp * cy - cr * sp * sy, cr * sp * cy + sr * cp * sy,
                            cr * cp * sy - sr * sp * cy), -1)  # fmt: skip
        for a, b in zip(roll_pitch_yaw(quat), (roll, pitch, yaw)):
            assert torch.allclose(a, b, atol=1e-5)
        feet = torch.randn(50, 4, 3)
        gravity = -rotation(roll, pitch, yaw)[:, 2]
        expected = feet @ rotation(roll, pitch, torch.zeros(50)).transpose(1, 2) - torch.tensor([0.0, 0.0, 0.022])
        assert torch.allclose(soles_from_gravity(feet, gravity), expected, atol=1e-5)


class TestCamera:
    def run(self, deception, n=40, steps=12, prepare=None):
        camera = DeceptiveCamera(CFG, flat_ground(), n, "cpu", deception)
        pose = torch.tensor([[0.0, 0.0, 0.35]]).repeat(n, 1), torch.zeros(n), torch.zeros(n), torch.zeros(n)
        if prepare:
            prepare(camera)
        seen, never = [], torch.zeros(n, dtype=torch.bool)
        for _ in range(steps):
            seen.append(camera.step(*pose, never))
        return camera, seen

    @pytest.mark.parametrize("kind", [CLEAN, GRASS, WATER])
    def test_what_the_camera_sees(self, kind):
        shares = {CLEAN: (0.0, 0.0), GRASS: (1.0, 0.0), WATER: (0.0, 1.0)}[kind]
        d = replace(QUIET, grass=shares[0], water=shares[1], everywhere=1.0, grass_gaps=0.0, water_missing=0.0)
        camera, seen = self.run(d)
        points = torch.tensor([[1.0, 0.0]]).expand(camera.n, 1, 2)
        offset = camera.seen_offset(points)[:, 0]
        for ids, grids in seen:
            for i, grid in zip(ids, grids):
                height = grid[grid > CFG.grid.empty].median() + 0.35
                assert height.item() == pytest.approx(offset[i].item(), abs=0.05 if kind != WATER else 0.12)
        assert (offset == 0.0).all() if kind == CLEAN else (offset > 0.04).all() if kind == GRASS else (offset < -0.08).all()

    def test_patches_have_borders(self):
        camera, _ = self.run(replace(QUIET, grass=1.0, everywhere=0.0), steps=1)
        xy = torch.rand(40, 400, 2) * 20.0
        share = (camera.seen_offset(xy) > 0.0).float().mean(1)
        assert 0.2 < share.mean() < 0.8

    def test_every_robot_gets_an_image_every_tenth_of_a_second(self):
        _, seen = self.run(QUIET, steps=25)
        count = torch.zeros(40)
        for ids, _ in seen[5:]:
            count[ids] += 1
        assert ((count == 4) | (count == 3)).all() and (count == 4).float().mean() > 0.7

    def test_no_image_from_before_a_reset_or_from_a_camera_that_is_off(self):
        camera, _ = self.run(QUIET, steps=10)
        pose = torch.tensor([[0.0, 0.0, 0.35]]).repeat(40, 1), torch.zeros(40), torch.zeros(40), torch.zeros(40)
        assert len(camera.step(*pose, torch.ones(40, dtype=torch.bool))[0]) == 0
        camera.state[:] = OFF
        camera.fail_left[:] = 10.0
        assert sum(len(camera.step(*pose, torch.zeros(40, dtype=torch.bool))[0]) for _ in range(20)) == 0


def small_net() -> TerrainEstimator:
    return TerrainEstimator(CFG.query, CFG.grid)


def random_batch(t=12, b=5):
    step, env = torch.arange(0, t, 3), torch.arange(0, t, 3) % b
    started = torch.zeros(t, b, dtype=torch.bool)
    started[0] = True
    started[7, 2] = True
    return torch.randn(t, b, 45) * 0.2, started, torch.randn(len(step), 3, GridCfg.size_x, GridCfg.size_y), step, env


class TestEstimators:
    def test_step_by_step_is_the_same_as_a_sequence(self):
        net, (obs, started, images, step, env) = small_net(), random_batch()
        whole, _ = net(obs, started, images, step, env, net.start(5, "cpu"))
        memory, parts = net.start(5, "cpu"), []
        for t in range(len(obs)):
            now = step == t
            out, memory = net(obs[t : t + 1], started[t : t + 1], images[now], step[now] * 0, env[now], memory)
            parts.append(out)
        for k in ("height", "variance", "trust", "state"):
            assert torch.allclose(whole[k], torch.cat([p[k] for p in parts]), atol=1e-5), k

    def test_a_reset_clears_the_memory(self):
        net, (obs, started, images, step, env) = small_net(), random_batch()
        other = obs.clone()
        other[:7, 2] += 1.0
        no_image = env != 2
        run = lambda o: net(o, started, images[no_image], step[no_image], env[no_image], net.start(5, "cpu"))[0]  # noqa: E731
        a, b = run(obs)["height"], run(other)["height"]
        assert torch.equal(a[7:, 2], b[7:, 2]) and not torch.equal(a[:7, 2], b[:7, 2])

    def test_the_blind_estimator_never_sees_the_camera(self):
        net, (obs, started, images, step, env) = small_net(), random_batch()
        a, b = (net(obs, started, i, step, env, net.start(5, "cpu"))[0] for i in (images, images + 1.0))
        assert torch.equal(a["blind"], b["blind"]) and torch.equal(a["state"], b["state"])
        assert not torch.equal(a["camera"], b["camera"])

    def test_the_selector_does_not_train_the_estimators(self):
        net, (obs, started, images, step, env) = small_net(), random_batch()
        out, _ = net(obs, started, images, step, env, net.start(5, "cpu"))
        ground = torch.zeros_like(out["height"])
        estimator_loss(out, ground, ground, torch.zeros(*obs.shape[:2], NUM_STATE))[1]["selector"].backward()
        touched = {k.split("_")[0] for k, p in net.named_parameters() if p.grad is not None and p.grad.abs().sum() > 0}
        assert touched == {"selector"}

    def test_the_loss_prefers_the_estimator_that_is_right(self):
        ground = torch.zeros(1, 1, 3)
        out = {"camera": ground + 0.2, "blind": ground, "camera_log_variance": ground - 7.0, "blind_log_variance": ground - 7.0,
               "state": torch.zeros(1, 1, NUM_STATE), "trust_logit": torch.zeros(1, 1, 3, requires_grad=True)}  # fmt: skip
        estimator_loss(out, ground, ground, torch.zeros(1, 1, NUM_STATE))[1]["selector"].backward()
        assert (out["trust_logit"].grad > 0).all()  # so the optimizer lowers the trust in the camera


class TestSharpener:
    def maps(self, n=8):
        ground = -0.35 + 0.15 * (torch.arange(33) >= torch.randint(8, 25, (n, 1))).float()
        ground = ground.unsqueeze(1).expand(-1, 21, -1)
        blurred = torch.nn.functional.avg_pool1d(ground.flatten(0, 1).unsqueeze(1), 5, 1, 2, count_include_pad=False)
        blurred = blurred.view(n, -1)
        same = {k: blurred for k in ("height", "camera", "blind")}
        rest = {"variance": torch.full_like(blurred, 4e-4), "camera_log_variance": torch.full_like(blurred, -7.8)}
        return ground.flatten(1), same | rest | {"trust": torch.full_like(blurred, 0.5)}

    def test_it_starts_without_a_change(self):
        _, maps = self.maps()
        height, log_variance = MapSharpener(CFG.query)(maps)
        assert torch.equal(height, maps["height"]) and torch.allclose(log_variance.exp(), maps["variance"], rtol=0.01)

    def test_it_learns_to_sharpen_steps(self):
        net = MapSharpener(CFG.query)
        optimizer = torch.optim.Adam(net.parameters(), 3e-3)
        for _ in range(60):
            ground, maps = self.maps(16)
            loss = sharp_loss(*net(maps), ground)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        ground, maps = self.maps(16)
        assert (net(maps)[0] - ground).abs().mean() < 0.5 * (maps["height"] - ground).abs().mean()


class Standing:
    """Robots that stand on flat ground."""

    device = "cpu"

    def __init__(self, n=20):
        self.num_envs, self.mesh, self.first = n, flat_ground(), True

    def step(self):
        n, zero = self.num_envs, torch.zeros(self.num_envs)
        obs = torch.zeros(n, 45)
        obs[:, 8] = -1.0
        position = torch.tensor([[0.0, 0.0, 0.349]]).repeat(n, 1)
        started, self.first = torch.full((n,), self.first), False
        return {"obs": obs, "state": torch.zeros(n, 15), "position": position, "roll": zero, "pitch": zero, "yaw": zero, "started": started}


class TestTraining:
    def test_a_few_steps_and_the_split_of_the_robots(self):
        trainer = FusionTrainer(Standing(), MapNet(CFG.grid, (8, 8, 8)), CFG, iterations=6)
        batch = trainer.rollout(20)
        batch["weight"] = trainer._entry_weight(batch)
        assert torch.allclose(batch["ground"], torch.tensor(-0.349), atol=1e-4)
        ids = torch.tensor([3, 11, 4])
        part = trainer._robots(batch, ids)
        whole = trainer._forward(batch, trainer.memory)[0]["height"][:, ids]
        alone = trainer._forward(part, tuple(m[ids] for m in trainer.memory))[0]["height"]
        assert torch.allclose(whole, alone, atol=1e-5)
        losses = [trainer.train_step(20, 2) for _ in range(6)]
        # The map losses are weighted with the variance, so only the state shows progress here.
        assert losses[-1]["state"] < losses[0]["state"]
        assert "clean/near/both" in trainer.evaluate(2, 20)

    def test_the_first_half_second_in_the_grass_counts_more(self):
        trainer = FusionTrainer(Standing(3), MapNet(CFG.grid, (8, 8, 8)), CFG)
        inside, started = torch.zeros(90, 3, dtype=torch.bool), torch.zeros(90, 3, dtype=torch.bool)
        inside[40:44, 0] = inside[50:52, 0] = True  # one entry, the second dip follows too soon
        inside[10, 1] = True  # nothing is known about the time before
        inside[40, 2] = started[45, 2] = True  # the robot is reset
        gap = torch.where(inside, -0.1, 0.1).unsqueeze(-1).expand(-1, -1, 4)
        batch = {"foot_gap": gap, "foot_covered": torch.ones(90, 3, 4, dtype=torch.bool), "started": started}
        parts = [{k: v[a:b] for k, v in batch.items()} for a, b in ((0, 45), (45, 90))]
        weight = torch.cat([trainer._entry_weight(part) for part in parts])
        assert set(weight.unique().tolist()) == {1.0, ENTRY_WEIGHT}
        assert (weight > 1.0).nonzero()[:, 0][(weight > 1.0).nonzero()[:, 1] == 0].tolist() == list(range(40, 65))
        assert (weight[:, 1] == 1.0).all() and (weight[:, 2] > 1.0).sum() == 5

    def test_the_reaction_is_measured_where_the_camera_is_fooled(self):
        ahead = torch.tensor([False, True])
        ground = torch.zeros(80, 3, 2)
        seen = ground.clone()
        seen[:, :2] = 0.2  # the third robot walks towards the end of the grass
        inside = torch.zeros(80, 3, dtype=torch.bool)
        inside[40] = True
        trust = torch.full((80, 3, 2), 0.9)
        trust[42:, 0] = 0.1
        data = {"ground": ground, "seen": seen, "trust": trust, "height": trust * 0.2, "started": torch.zeros(80, 3, dtype=torch.bool),
                "foot_gap": torch.where(inside, -0.1, 0.1).unsqueeze(-1), "foot_covered": torch.ones(80, 3, 1, dtype=torch.bool)}  # fmt: skip
        result = FusionTrainer._reaction(data, ahead)
        assert result["entry/count"] == 2.0 and result["entry/distrust before %"] == 0.0
        assert result["entry/distrust after 40 ms %"] == 50.0 and result["entry/distrust after 480 ms %"] == 50.0
        assert result["entry/error before cm"] == pytest.approx(18.0) and result["entry/error after 40 ms cm"] == pytest.approx(10.0)

    def test_continue_with_an_older_model(self, tmp_path):
        a, b = (FusionTrainer(Standing(), MapNet(CFG.grid, (8, 8, 8)), CFG) for _ in range(2))
        torch.save({"model": a.net.state_dict()}, tmp_path / "old.pt")
        b.load(tmp_path / "old.pt")
        assert all(torch.equal(v, b.net.state_dict()[k]) for k, v in a.net.state_dict().items())
        a.save(tmp_path / "new.pt", 1)
        torch.nn.init.ones_(b.sharpener.out.bias)
        b.load(tmp_path / "new.pt")
        assert (b.sharpener.out.bias == 0.0).all()

    def test_prepared_images(self):
        net = MapNet(CFG.grid, (8, 8, 8))
        grids = torch.full((2, 48, 32), CFG.grid.empty)
        grids[0] = -0.3
        assert prepare_images(net, grids)[:, 2].mean((1, 2)).tolist() == [1.0, 0.0]
        assert prepare_images(net, grids[:0]).shape == (0, 3, 48, 32)
