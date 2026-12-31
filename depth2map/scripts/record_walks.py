"""Record walks of a blind HIMLoco policy in MuJoCo, to train and test m02 without Isaac Lab.

    python scripts/record_walks.py <run>/exported/policy.pt --scene <unitree_mujoco>/unitree_robots/go2/scene_himloco.xml

Writes the observations of the policy without noise, the poses, the state of the feet and the mesh of the ground.
"""

import argparse
import sys
from pathlib import Path

import mujoco
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from depth2map.raycast import Mesh  # noqa: E402
from depth2map.robot import DEFAULT_JOINT_POS, FOOT_RADIUS  # noqa: E402

LEGS = ("FL", "FR", "RL", "RR")
JOINTS = [f"{leg}_{joint}_joint" for joint in ("hip", "thigh", "calf") for leg in LEGS]
STIFFNESS, DAMPING, SCALE = 25.0, 1.5, 0.25
TORQUE = np.repeat((23.7, 23.7, 44.9), 4)
BOX_FACES = np.array(
    [[0, 1, 3], [0, 3, 2], [4, 6, 7], [4, 7, 5], [0, 4, 5], [0, 5, 1], [2, 3, 7], [2, 7, 6], [0, 2, 6], [0, 6, 4],
     [1, 5, 7], [1, 7, 3]]
)  # fmt: skip


def ground_mesh(model) -> tuple[np.ndarray, np.ndarray]:
    """Triangles of everything that hangs on the world body."""
    vertices, faces, count = [], [], 0

    def add(v, f):
        nonlocal count
        vertices.append(v)
        faces.append(f + count)
        count += len(v)

    for i in range(model.ngeom):
        if model.geom_bodyid[i] != 0:
            continue
        size, position, matrix = model.geom_size[i], model.geom_pos[i], np.zeros(9)
        mujoco.mju_quat2Mat(matrix, model.geom_quat[i])
        matrix = matrix.reshape(3, 3)
        kind = model.geom_type[i]
        if kind == mujoco.mjtGeom.mjGEOM_BOX:
            corners = np.array([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)]) * size
            add(corners @ matrix.T + position, BOX_FACES)
        elif kind == mujoco.mjtGeom.mjGEOM_PLANE:
            corners = np.array([[x, y, 0.0] for x in (-200, 200) for y in (-200, 200)])
            add(corners + position, np.array([[0, 2, 3], [0, 3, 1]]))
        elif kind == mujoco.mjtGeom.mjGEOM_HFIELD:
            h = model.geom_dataid[i]
            rows, cols, start = model.hfield_nrow[h], model.hfield_ncol[h], model.hfield_adr[h]
            sx, sy, sz, _ = model.hfield_size[h]
            z = model.hfield_data[start : start + rows * cols].reshape(rows, cols) * sz
            y, x = np.meshgrid(np.linspace(-sy, sy, rows), np.linspace(-sx, sx, cols), indexing="ij")
            k = np.arange(rows * cols).reshape(rows, cols)
            a, b, c, d = (v.ravel() for v in (k[:-1, :-1], k[:-1, 1:], k[1:, :-1], k[1:, 1:]))
            add(np.stack((x, y, z), -1).reshape(-1, 3) @ matrix.T + position,
                np.concatenate((np.stack((a, b, d), 1), np.stack((a, d, c), 1))))
        else:
            raise ValueError(f"The ground has a geom of type {kind}, which is not supported.")
    return np.concatenate(vertices).astype(np.float32), np.concatenate(faces).astype(np.int32)


def random_command(rng):
    kind = rng.random()
    if kind < 0.1:
        return np.zeros(3)
    if kind < 0.65:
        return np.array([rng.uniform(0.3, 1.0), 0.0, rng.uniform(-0.3, 0.3)])
    if kind < 0.75:
        return np.array([0.0, 0.0, rng.uniform(-1.0, 1.0)])
    return np.array([rng.uniform(-0.5, 0.8), rng.uniform(-0.4, 0.4), rng.uniform(-0.8, 0.8)])


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("policy", type=Path)
    parser.add_argument("--scene", type=Path, required=True)
    parser.add_argument("--walks", type=int, default=40)
    parser.add_argument("--seconds", type=float, default=20.0)
    parser.add_argument("--out", type=Path, default=Path("walks.npz"))
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    torch.set_num_threads(1)
    rng = np.random.default_rng(args.seed)
    policy = torch.jit.load(str(args.policy), map_location="cpu").eval()
    model = mujoco.MjModel.from_xml_path(str(args.scene))
    data = mujoco.MjData(model)
    substeps = round(0.02 / model.opt.timestep)
    q_index = np.array([model.joint(j).qposadr[0] for j in JOINTS])
    v_index = np.array([model.joint(j).dofadr[0] for j in JOINTS])
    motor = {model.actuator_trnid[a, 0]: a for a in range(model.nu)}
    motors = np.array([motor[model.joint(j).id] for j in JOINTS])
    feet = [model.geom(leg).id for leg in LEGS]
    base = model.jnt_bodyid[0]
    default = np.array(DEFAULT_JOINT_POS)
    vertices, faces = ground_mesh(model)
    mesh = Mesh(vertices, faces, "cpu")
    steps = round(args.seconds / 0.02)
    out = {k: np.zeros((args.walks, steps, n), np.float32) for k, n in (("obs", 45), ("pose", 7), ("state", 15))}
    started = np.zeros((args.walks, steps), bool)
    falls = 0

    for walk in range(args.walks):
        fresh = True
        for step in range(steps):
            if fresh:
                key = rng.integers(model.nkey) if model.nkey else -1
                mujoco.mj_resetDataKeyframe(model, data, key) if key >= 0 else mujoco.mj_resetData(model, data)
                yaw = rng.uniform(-np.pi, np.pi)
                data.qpos[:2] += rng.uniform(-0.3, 0.3, 2)
                data.qpos[3:7] = np.cos(yaw / 2), 0.0, 0.0, np.sin(yaw / 2)
                data.qpos[q_index] = default
                xy = data.qpos[:2] + rng.uniform(-0.2, 0.2, (16, 2))
                data.qpos[2] = mesh.height(torch.tensor(xy, dtype=torch.float32)).max().item() + 0.37
                mujoco.mj_forward(model, data)
                history, action = np.zeros((6, 45), np.float32), np.zeros(12)
                command_left, age, old_soles = 0, 0, None
            if command_left == 0:
                command, command_left = random_command(rng), rng.integers(200, 400)
            command_left -= 1
            rotation = data.xmat[base].reshape(3, 3)
            q, dq = data.qpos[q_index], data.qvel[v_index]
            obs = np.concatenate(
                (command, data.qvel[3:6] * 0.25, rotation.T @ (0.0, 0.0, -1.0), q - default, dq * 0.05, action)
            ).astype(np.float32)
            soles = data.geom_xpos[feet] - (0.0, 0.0, FOOT_RADIUS)
            ground = mesh.height(torch.tensor(soles[:, :2], dtype=torch.float32)).numpy()
            force = np.zeros(4)
            touched = False
            for c in range(data.ncon):
                contact, wrench = data.contact[c], np.zeros(6)
                mujoco.mj_contactForce(model, data, c, wrench)
                for g in contact.geom:
                    if g in feet:
                        force[feet.index(g)] += wrench[0]
                    touched |= model.geom_bodyid[g] == base and wrench[0] > 1.0
            touching = force > 1.0
            height = np.where(touching, 0.0, np.clip(soles[:, 2] - ground, 0.0, 0.3)) * 10.0
            speed = np.zeros(4) if fresh else (soles[:, 2] - old_soles[:, 2]) / 0.02
            old_soles = soles.copy()
            out["obs"][walk, step] = obs
            out["pose"][walk, step] = data.qpos[:7]
            out["state"][walk, step] = np.concatenate(
                ((rotation.T @ data.qvel[:3]) * 2.0, height, touching, np.clip(speed, -3.0, 3.0))
            )
            started[walk, step] = fresh
            fresh = False
            age += 1
            history = np.concatenate((obs[None], history[:-1]))
            with torch.no_grad():
                action = policy(torch.from_numpy(history.reshape(1, -1).copy()))[0].double().numpy()
            for _ in range(substeps):
                target = default + SCALE * action
                torque = STIFFNESS * (target - data.qpos[q_index]) - DAMPING * data.qvel[v_index]
                data.ctrl[motors] = np.clip(torque, -TORQUE, TORQUE)
                mujoco.mj_step(model, data)
            lost = age > 25 and touched
            falls += lost
            if lost or age >= 1000 or not np.isfinite(data.qpos).all():
                fresh = True
        print(f"walk {walk + 1} of {args.walks}, {falls} falls", flush=True)
    np.savez_compressed(args.out, vertices=vertices, faces=faces, started=started, **out)
    print(f"Saved {args.out}")


if __name__ == "__main__":
    main()
