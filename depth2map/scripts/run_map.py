"""Make the map of the ground from the depth camera while the robot walks, and send it to the controller.

    python scripts/run_map.py logs/<m02 run>/model.pt                   the memory of m02, needs no odometry
    python scripts/run_map.py logs/<m02 run>/model.pt --method fusion   rules of AME-2, needs the position of the robot

Needs PyTorch and unitree_sdk2_python, but no Isaac Lab and no GPU. All topics have the type unitree_go::msg::dds_::HeightMap_:

    rt/depth_image, in   depth along the optical axis [m], 106 x 60 pixels from the top left, 0 without depth, at 10 Hz
    rt/policy_obs, in    the 45 newest measurements of the policy, from go2_ctrl at 50 Hz
    rt/height_map, out   693 heights and 693 deviations [m], one answer to every rt/policy_obs

The stamps are seconds of the clock that does not jump (CLOCK_MONOTONIC), so all programs have to run on one computer.
Without images for ``--patience`` seconds it sends nothing, and the controller walks blind.
"""

import argparse
import math
import sys
import time
from collections import deque
from pathlib import Path

import numpy as np
import torch
from cyclonedds.domain import Domain, DomainParticipant
from cyclonedds.pub import DataWriter
from cyclonedds.sub import DataReader
from cyclonedds.topic import Topic
from unitree_sdk2py.idl.unitree_go.msg.dds_ import HeightMap_, LowState_, SportModeState_

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from depth2map.online import FusedMap, LearnedMap  # noqa: E402


NETWORK = """<CycloneDDS><Domain Id="any"><General><Interfaces>
<NetworkInterface name="{}" priority="default" multicast="default"/>
</Interfaces></General></Domain></CycloneDDS>"""


class Newest:
    """A reader that keeps only the newest message. ``take`` gives it once, then None."""

    def __init__(self, participant, topic: str, kind):
        self.reader = DataReader(participant, Topic(participant, topic, kind))

    def take(self):
        messages = [m for m in self.reader.take(1) if isinstance(m, self.reader.topic.data_type)]
        return messages[-1] if messages else None


def yaw_of(quaternion) -> float:
    w, x, y, z = quaternion
    return math.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))


def run(args):
    torch.set_num_threads(1)
    kind = {"m02": LearnedMap, "fusion": FusedMap}[args.method]
    robot = kind(args.model, args.device, None if args.pitch is None else math.radians(args.pitch))
    camera, query = robot.cfg.camera, robot.cfg.query
    width, height = round(query.length / query.resolution) + 1, round(query.width / query.resolution) + 1

    domain = Domain(args.domain, NETWORK.format(args.network))  # has to stay alive
    participant = DomainParticipant(args.domain)
    images, measurements = Newest(participant, "rt/depth_image", HeightMap_), Newest(participant, "rt/policy_obs", HeightMap_)
    sport, low = Newest(participant, "rt/sportmodestate", SportModeState_), Newest(participant, "rt/lowstate", LowState_)
    writer = DataWriter(participant, Topic(participant, "rt/height_map", HeightMap_))
    print(f"Method {args.method}. Waiting for depth images and a running policy.", flush=True)

    past = deque(maxlen=50)  # one second of stamp, gravity, position, yaw
    last_image, active, position, yaw, spent, steps, told = None, False, None, 0.0, 0.0, 0, 0.0
    while True:
        message = measurements.take()
        if message is None:
            time.sleep(0.0005)
            continue
        begin = time.monotonic()
        obs = np.array(message.data, dtype=np.float32)
        if obs.shape != (45,):
            raise ValueError(f"rt/policy_obs has {obs.size} values, not 45.")
        old = position
        if (state := sport.take()) is not None:
            position = np.array(state.position, dtype=np.float32)
        if (state := low.take()) is not None:
            yaw = yaw_of(state.imu_state.quaternion)
        # Nothing that was remembered holds after a break or after the robot was put somewhere else.
        jumped = position is not None and old is not None and np.linalg.norm(position - old) > 0.3
        if past and (jumped or message.stamp - past[-1][0] > 0.5):
            robot.reset()
            past.clear()
            print("New start, the map is empty.", flush=True)
        past.append((message.stamp, obs[6:9].copy(), position, yaw))

        new = {}
        image = images.take()
        if image is not None:
            if (image.width, image.height) != (camera.width, camera.height):
                size = f"{image.width} x {image.height} pixels, not {camera.width} x {camera.height}"
                raise ValueError(f"The depth image has {size}.")
            last_image = begin
            stamp, gravity, there, heading = min(past, key=lambda p: abs(p[0] - image.stamp))
            if abs(stamp - image.stamp) < 0.03:
                depth = np.array(image.data, dtype=np.float32).reshape(camera.height, camera.width)
                new = {
                    "image": depth,
                    "image_gravity": gravity,
                    "image_position": there,
                    "image_yaw": heading,
                    "image_age": round((message.stamp - image.stamp) / 0.02),
                }
        if args.method == "fusion" and (position is None or (new and new["image_position"] is None)):
            continue
        heights, deviation = robot.step(obs, position=position, yaw=yaw, **new)

        seeing = last_image is not None and begin - last_image < args.patience
        if seeing != active:
            active, spent, steps, told = seeing, 0.0, 0, begin
            print("Images arrive, sending the map." if active else "No images, the controller walks blind.", flush=True)
        if not active:
            continue
        data = torch.cat((heights, deviation)).tolist()
        origin = [-0.5 * query.length, -0.5 * query.width]
        writer.write(HeightMap_(message.stamp, "heading", query.resolution, width, height, origin, data))
        spent, steps = max(spent, time.monotonic() - begin), steps + 1
        if begin - told > 10.0:
            print(f"{steps / (begin - told):.0f} maps per second, at most {1000 * spent:.0f} ms each", flush=True)
            spent, steps, told = 0.0, 0, begin


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("model", type=Path, help="model.pt of m02")
    parser.add_argument("--method", choices=("m02", "fusion"), default="m02")
    parser.add_argument("--network", default="lo", help="network interface, as -n of go2_ctrl")
    parser.add_argument("--domain", type=int, default=0)
    parser.add_argument("--pitch", type=float, help="tilt of the camera in degrees, by default that of the training")
    parser.add_argument("--patience", type=float, default=0.5, help="seconds without an image until the map stops")
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    try:
        run(args)
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
