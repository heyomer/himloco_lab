"""The training of the policy with the map of a camera (j01), on a robot that only exists as numbers, without Isaac Lab."""

import math
import sys
import types
from dataclasses import asdict
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from depth2map.config import Config
from depth2map.deception import CLEAN, WORKING, DeceptionCfg, DeceptiveCamera
from depth2map.estimators import MapSharpener, TerrainEstimator
from depth2map.model import MapNet
from depth2map.raycast import Mesh

PACKAGE = Path(__file__).resolve().parents[2] / "source" / "himloco_lab" / "himloco_lab"
ROBOTS = 24


@pytest.fixture(scope="module", autouse=True)
def packages():
    """The packages without what their __init__ files import, as that needs Isaac Lab."""
    names = {"himloco_lab": PACKAGE, "himloco_lab.rsl_rl": PACKAGE / "rsl_rl",
             "himloco_lab.rsl_rl.algorithms": PACKAGE / "rsl_rl" / "algorithms"}  # fmt: skip
    for name, folder in names.items():
        sys.modules[name] = types.ModuleType(name)
        sys.modules[name].__path__ = [str(folder)]
    yield
    for name in [k for k in sys.modules if k.split(".")[0] == "himloco_lab"]:
        del sys.modules[name]


def flat_ground() -> Mesh:
    corners = torch.tensor([[-20.0, -20.0, 0.0], [20.0, -20.0, 0.0], [20.0, 20.0, 0.0], [-20.0, 20.0, 0.0]])
    return Mesh(corners.numpy(), torch.tensor([[0, 1, 2], [0, 2, 3]], dtype=torch.int32).numpy(), "cpu")


@pytest.fixture
def camera_map(tmp_path):
    torch.manual_seed(0)
    cfg = Config()
    map_net, net, sharpener = MapNet(cfg.grid), TerrainEstimator(grid_memory=True), MapSharpener()
    torch.save({"model": net.state_dict(), "sharpener": sharpener.state_dict(), "map_net": map_net.state_dict(),
                "channels": map_net.channels, "config": asdict(cfg), "grid_memory": True}, tmp_path / "model.pt")  # fmt: skip
    return str(tmp_path / "model.pt")


class Scene(dict):
    pass


class Robots:
    """Robots that slide ahead. The first eight are on terrain with holes."""

    def __init__(self, mesh):
        self.num_envs, self.step_dt = ROBOTS, 0.02
        self.unwrapped, self.time = self, 0
        pose = torch.zeros(ROBOTS, 7)
        pose[:, 2], pose[:, 3] = 0.349, 1.0
        self.episode_length_buf = torch.zeros(ROBOTS, dtype=torch.long)
        self.scene = Scene(robot=SimpleNamespace(data=SimpleNamespace(root_link_pose_w=pose)))
        self.scene.sensors = {"contact_forces": SimpleNamespace(_ground=mesh._mesh)}
        self.pose = pose
        self._on_terrain = {("gaps",): torch.arange(ROBOTS) < 8}
        self.measure()

    def measure(self):
        self.obs = 0.05 * torch.randn(ROBOTS, 270)
        self.obs[:, 6:9] = torch.tensor([0.0, 0.0, -1.0])
        self.critic = torch.cat((self.obs[:, :45], torch.rand(ROBOTS, 221)), 1)

    def get_observations(self):
        return self.obs

    def step(self, every=6):
        self.pose[:, 0] += 0.01
        self.episode_length_buf += 1
        self.time += 1
        done = (self.time + torch.arange(ROBOTS)) % every == 0  # every robot ends equally often
        self.episode_length_buf[done] = 0
        self.measure()
        return torch.ones(ROBOTS), done, {"time_outs": done & (torch.arange(ROBOTS) % 2 == 0)}


def make(camera_map, monkeypatch, missing=0.2):
    from himloco_lab.rsl_rl.algorithms.perceptive_ppo import PerceptivePPO
    from himloco_lab.rsl_rl.modules.perceptive_actor_critic import PerceptiveActorCritic

    curriculums = types.ModuleType("curriculums")
    curriculums.on_terrain = lambda env, names: env._on_terrain[tuple(names)]
    monkeypatch.setitem(sys.modules, "himloco_lab.tasks.locomotion.mdp.curriculums", curriculums)
    for name in ("himloco_lab.tasks", "himloco_lab.tasks.locomotion", "himloco_lab.tasks.locomotion.mdp"):
        monkeypatch.setitem(sys.modules, name, types.ModuleType(name))
    torch.manual_seed(0)
    env = Robots(flat_ground())
    sizes = {"actor_hidden_dims": [32, 16, 16], "critic_hidden_dims": [32, 16, 16]}
    net = PerceptiveActorCritic(270, 266, 45, 12, **sizes)
    ppo = PerceptivePPO(net, critic_only_iterations=0, missing_maps=missing, map_terrains=["gaps"], camera_map=camera_map,
                        num_learning_epochs=1, num_mini_batches=2)  # fmt: skip
    ppo.attach(env)
    ppo.init_storage(ROBOTS, 12, [270], [266], [12])
    return env, ppo


def rollout(env, ppo, steps=12):
    rows = []
    with torch.inference_mode():
        for _ in range(steps):
            ppo.act(env.obs, env.critic)
            rows.append({k: v.clone() for k, v in ppo._now.items()})
            ppo.process_env_step(*env.step(), env.critic.clone())
        ppo.compute_returns(env.critic)
    return rows


def test_the_share_of_true_maps_follows_the_rewards(camera_map, monkeypatch):
    env, ppo = make(camera_map, monkeypatch)
    calls, step = [], ppo.view.camera.step
    monkeypatch.setattr(ppo.view.camera, "step", lambda *a: calls.append(a[4][:, :45].clone()) or step(*a))
    rows = rollout(env, ppo)
    assert not any(r["by_camera"].any() for r in rows)  # it starts with the true map
    assert len(calls) == 13 and torch.equal(calls[-1], env.obs[:, :45])
    ppo.update()
    assert ppo.metrics["Map/true_share"] == 1.0  # too few episodes yet

    ppo._returns[:600], ppo._finished = torch.tensor([10.0, 30.0]).repeat(300), 600
    ppo._returns[600:] = 1e6  # places that no episode has filled yet
    metrics = ppo._map_metrics()
    assert metrics["Map/true_share"] == pytest.approx(math.tanh(0.5), abs=1e-3)
    ppo._returns[:600] = -1.0
    assert ppo._map_metrics()["Map/true_share"] == 1.0


def test_robots_get_the_camera_map_and_the_policy_learns(camera_map, monkeypatch):
    env, ppo = make(camera_map, monkeypatch, missing=0.5)
    ppo.view.true_share = 0.0
    before = [p.clone() for p in ppo.actor_critic.parameters()]
    rows = rollout(env, ppo)
    holes, last = torch.arange(ROBOTS) < 8, rows[-1]
    assert not last["off"][holes].any() and last["off"].any()
    assert torch.equal(last["by_camera"], ~last["off"])
    # Nobody changes the map within an episode, and the untrained camera map is not the true one with its errors.
    for a, b in zip(rows[:-1], rows[1:]):
        assert torch.equal(a["by_camera"][~b["started"]], b["by_camera"][~b["started"]])
    assert (last["height"] - last["truth"])[last["off"]].abs().max() < 0.02  # flat ground is also what a missing map says
    assert torch.isfinite(last["height"]).all() and (last["sure"][last["off"]] < 0.01).all()
    ppo.update()
    assert any((p - q).abs().max() > 0 for p, q in zip(before, ppo.actor_critic.parameters()))
    m = ppo.metrics
    assert m["Map/falls_holes_camera"] == pytest.approx(0.5) and "Map/falls_holes_true" not in m and "Map/camera_error_holes_cm" in m
    # A second round works with what the first one has left.
    rollout(env, ppo)
    ppo.update()


def test_without_a_camera_map_nothing_changes(monkeypatch):
    env, ppo = make(None, monkeypatch)
    rows = rollout(env, ppo)
    assert ppo.view.camera is None and not rows[-1]["by_camera"].any()
    ppo.update()
    assert "Map/true_share" not in ppo.metrics and "Map/falls_holes_true" in ppo.metrics


def test_some_robots_always_have_a_clear_camera():
    clear = torch.arange(40) < 20
    always = DeceptionCfg(grass=0.5, water=0.5, fail_rate=20.0, bad_mount=1.0)
    camera = DeceptiveCamera(Config(), flat_ground(), 40, "cpu", always, clear)
    zero = torch.zeros(40)
    position = torch.zeros(40, 3)
    position[:, 2] = 0.35
    for _ in range(10):
        camera.step(position, zero, zero, zero, torch.zeros(40, dtype=torch.bool))
    assert (camera.kind[clear] == CLEAN).all() and (camera.state[clear] == WORKING).all()
    assert (camera.tilt[clear].abs() <= Config().noise.mount_tilt).all()
    assert (camera.kind[~clear] != CLEAN).all() and (camera.state[~clear] != WORKING).any()
