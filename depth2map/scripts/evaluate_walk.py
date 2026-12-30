"""Map a recorded walk in MuJoCo and compare the map with the true ground.

    python scripts/evaluate_walk.py model.pt --log walk.csv --scene scene_stairs.xml

The log comes from the --eval-test stairs run of heyomer/unitree_mujoco (branch turn-and-stairs-tests). The depth
images are cast in MuJoCo with the robot at its logged joint angles, so its own legs are in them. Three maps are built
from the same images: with the network, with the network only where nothing was measured, and from the points alone.
"""

import argparse
import csv
import sys
from pathlib import Path

import mujoco
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from depth2map.geometry import rotation  # noqa: E402
from depth2map.mapper import Mapper, load_checkpoint  # noqa: E402
from depth2map.metrics import near_edge  # noqa: E402
from depth2map.noise import camera_noise  # noqa: E402


class World:
    def __init__(self, scene: Path, camera):
        self.model = mujoco.MjModel.from_xml_path(str(scene))
        self.data = mujoco.MjData(self.model)
        self.camera = camera
        self.base = next(
            self.model.jnt_bodyid[j] for j in range(self.model.njnt) if self.model.jnt_type[j] == mujoco.mjtJoint.mjJNT_FREE
        )
        # The ground is everything that hangs on the world body.
        self.static = [i for i in range(self.model.ngeom) if self.model.geom_bodyid[i] == 0]

    def pose(self, row):
        r = rotation(*(torch.tensor([row[k]], dtype=torch.float64) for k in ("roll", "pitch", "yaw")))[0].numpy()
        self.data.qpos[:3] = row["x"], row["y"], row["base_z"] + row["ground_z"]
        quat = np.zeros(4)
        mujoco.mju_mat2Quat(quat, r.flatten())
        self.data.qpos[3:7] = quat
        for j in range(self.model.njnt):
            name = self.model.joint(j).name.removesuffix("_joint")
            if f"{name}_q" in row:
                self.data.qpos[self.model.jnt_qposadr[j]] = row[f"{name}_q"]
        mujoco.mj_kinematics(self.model, self.data)
        return r

    def depth(self, r, rays, shift, tilt):
        zero = torch.zeros(1, dtype=torch.float64)
        mount = (rotation(zero, zero + self.camera.pitch, zero) @ rotation(*tilt.view(3, 1)))[0].numpy()
        length = np.linalg.norm(rays, axis=-1).reshape(-1)
        directions = (rays.reshape(-1, 3) / length[:, None]) @ (r @ mount).T
        origin = self.data.qpos[:3] + r @ (np.array(self.camera.position) + shift)
        # One ray at a time: mj_multiRay misses the floor plane in this scene once the robot is some metres away.
        distance, on_robot, geom = np.zeros(len(directions)), 0, np.zeros(1, np.int32)
        for i, direction in enumerate(directions):
            hit = mujoco.mj_ray(self.model, self.data, origin, direction, None, 1, int(self.base), geom)
            if 0.0 <= hit < 10.0:
                distance[i] = hit
                on_robot += self.model.geom_bodyid[geom[0]] != 0
        return (distance / length).reshape(rays.shape[:2]), on_robot / len(directions)

    def heights(self, xy):
        """True height at world points (N, 2): the top of the boxes and of the floor."""
        z = np.full(len(xy), -np.inf)
        for i in self.static:
            m, size = self.model, self.model.geom_size[i]
            if m.geom_type[i] == mujoco.mjtGeom.mjGEOM_PLANE:
                z = np.maximum(z, m.geom_pos[i, 2])
            elif m.geom_type[i] == mujoco.mjtGeom.mjGEOM_BOX:
                inside = (np.abs(xy - m.geom_pos[i, :2]) <= size[:2]).all(1)
                z = np.where(inside, np.maximum(z, m.geom_pos[i, 2] + size[2]), z)
        return z


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("model", type=Path)
    parser.add_argument("--log", type=Path, required=True)
    parser.add_argument("--scene", type=Path, required=True)
    parser.add_argument("--rate", type=float, default=10.0, help="depth images per second")
    parser.add_argument("--pitch", type=float, help="tilt of the camera in degrees, default is that of the training")
    parser.add_argument("--drift", type=float, default=0.0, help="odometry drift, m per metre walked, on x, y and z")
    parser.add_argument("--plot", type=Path, help="write a picture of the map along the walk")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    torch.set_num_threads(1)
    rng = np.random.default_rng(args.seed)
    net, cfg = load_checkpoint(args.model, "cpu", None if args.pitch is None else np.radians(args.pitch).item())
    mappers = {"network": Mapper(net, cfg, 1, "cpu"), "fill only": Mapper(net, cfg, 1, "cpu", fill_only=True),
               "points only": Mapper(None, cfg, 1, "cpu")}
    world = World(args.scene, cfg.camera)
    rays = mappers["network"].rays.double().numpy()
    points = mappers["network"].map.query_points
    # Parts of the area that the policy sees, along x.
    parts = {"in front": points[:, 0] > 0.28, "under the body": points[:, 0].abs() <= 0.28, "behind": points[:, 0] < -0.28}

    with open(args.log) as file:
        rows = [{k: float(v) for k, v in row.items()} for row in csv.DictReader(file)]
    errors = {name: [] for name in mappers}
    truths, robot_share, track = [], [], []
    walked, last, direction = 0.0, None, rng.choice([-1.0, 1.0], 3)
    # The camera sits a little off its nominal mount, the same during the whole walk.
    shift = rng.uniform(-1.0, 1.0, 3) * cfg.noise.mount_shift
    tilt = torch.tensor(rng.uniform(-1.0, 1.0, 3) * cfg.noise.mount_tilt)
    next_time = 0.0
    for row in rows:
        if row["time"] < next_time:
            continue
        next_time += 1.0 / args.rate
        r = world.pose(row)
        exact, share = world.depth(r, rays, shift, tilt)
        robot_share.append(share)
        depth = camera_noise(torch.tensor(exact, dtype=torch.float32)[None], cfg.camera, cfg.noise)
        true_position = world.data.qpos[:3].copy()
        walked += 0.0 if last is None else np.linalg.norm(true_position[:2] - last[:2])
        last = true_position
        # The robot believes its odometry.
        position = torch.tensor(true_position + walked * args.drift * direction, dtype=torch.float32)[None]
        roll, pitch, yaw = (torch.tensor([row[k]], dtype=torch.float32) for k in ("roll", "pitch", "yaw"))
        roll, pitch = (a + (2 * torch.rand(1) - 1) * cfg.noise.imu_tilt for a in (roll, pitch))
        c, s = np.cos(row["yaw"]), np.sin(row["yaw"])
        xy = points.double().numpy() @ np.array([[c, s], [-s, c]]) + true_position[:2]
        truth = world.heights(xy) - true_position[2]
        truths.append(truth)
        for name, mapper in mappers.items():
            mapper.update(depth, position, roll, pitch, yaw)
            errors[name].append((mapper.query(position, yaw)[0][0].double().numpy() - truth))
        track.append((true_position[0], position[0, 0].item()))

    q = cfg.query
    truth = torch.tensor(np.array(truths)).view(len(truths), round(q.width / q.resolution) + 1, -1)
    edge = near_edge(truth).flatten(1).numpy()
    print(f"{len(truths)} images, {walked:.1f} m walked, drift {args.drift:.1%}, "
          f"robot in {100 * np.mean(robot_share):.2f}% of the pixels")
    print(f"{'':14s}{'part':16s}{'mean':>8s}{'P95':>8s}{'<3 cm':>8s}{'flat':>8s}{'edges':>8s}   (cm, share in %)")
    for name in mappers:
        e = np.abs(np.array(errors[name])) * 100
        for part, mask in parts.items():
            m = mask.numpy()
            flat, step = e[:, m][~edge[:, m]], e[:, m][edge[:, m]]
            print(f"{name:14s}{part:16s}{e[:, m].mean():8.1f}{np.percentile(e[:, m], 95):8.1f}"
                  f"{100 * (e[:, m] < 3).mean():8.1f}{flat.mean():8.1f}{step.mean():8.1f}")

    if args.plot:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        x = points.view(-1, truth.shape[2], 2)[truth.shape[1] // 2, :, 0].numpy()
        middle = slice(truth.shape[1] // 2 * truth.shape[2], (truth.shape[1] // 2 + 1) * truth.shape[2])
        chosen = np.linspace(0, len(truths) - 1, 12).astype(int)
        figure, axes = plt.subplots(3, 4, figsize=(14, 7), sharex=True, sharey=True)
        for axis, i in zip(axes.flat, chosen):
            axis.step(x, truths[i][middle], where="mid", color="0.2", lw=3, label="true ground")
            axis.step(x, (truths[i] + errors["points only"][i])[middle], where="mid", color="tab:orange", label="points only")
            axis.step(x, (truths[i] + errors["network"][i])[middle], where="mid", color="tab:blue", label="network")
            axis.set_title(f"x = {track[i][0]:.1f} m", fontsize=9)
        axes[0, 0].legend(fontsize=7)
        figure.supxlabel("ahead of the base [m]")
        figure.supylabel("height relative to the base [m]")
        figure.tight_layout()
        figure.savefig(args.plot, dpi=90)


if __name__ == "__main__":
    main()
