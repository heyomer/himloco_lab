# depth2map

Terrain height map of the Go2 from a depth camera, after the neural mapping of AME-2 (arXiv 2601.08485).

```
depth image -> points -> highest point per 4 cm cell -> network: height and variance -> map around the robot -> 17x11 heights for the policy
                                                        (m01)                          (m02)
```

The network learns from ray-cast images of random terrain. It needs PyTorch, Warp and NumPy, not Isaac Sim, and no
robot policy. The policy and the map can therefore be trained separately.

## Train (m01)

```bash
cd depth2map
python -m pytest tests                                   # a few seconds, CPU
python scripts/train.py --frames 2e6 --run_name check    # shows the speed and that the errors fall
python scripts/train.py --run_name m01                   # 54 million frames
tensorboard --logdir logs
```

If the GPU runs out of memory use `--batch 2048`. The printed errors are on terrain that the training never sees:

| name | meaning |
|---|---|
| seen cm | cells with a measurement, away from steps |
| seen edge cm | cells with a measurement that touch a step higher than 4 cm |
| hidden cm | cells without a measurement: behind steps, beside or beyond the image |
| raw ... cm | the same cells before the network |
| within 3 cm % | share of the measured cells |
| inside 2 sigma % | cells whose error is below twice the predicted deviation, 95 is ideal |

## Try the map on a recorded walk (m02)

```bash
python scripts/evaluate_walk.py logs/<run>/model.pt --log <walk>.csv --scene <unitree_mujoco>/unitree_robots/go2/scene_stairs.xml --plot walk.png
```

The walk is a log of `--eval-test stairs` from `heyomer/unitree_mujoco`, branch `turn-and-stairs-tests`. Add
`--drift 0.02` for an odometry that drifts 2 cm per metre on every axis.

`python scripts/export.py logs/<run>/model.pt` writes ONNX and TorchScript for the robot.

### First numbers

A small network (193,000 parameters, a quarter of the pixels, 500,000 frames on a CPU instead of 54 million) on the
18.9 m stairs walk with steps of 8, 13 and 18 cm. Mean of three camera errors, no odometry drift, error in cm:

| map | in front: mean / P95 / share below 3 cm | under the body |
|---|---|---|
| points only | 3.7 / 17.3 / 86 % | 5.2 / 25.4 / 77 % |
| network, rule of AME-2 (one run, no camera mount error) | 3.5 / 10.7 / 58 % | 5.1 / 13.9 / 40 % |
| network, measured cells kept | 2.6 / 9.6 / 75 % | 3.2 / 12.4 / 71 % |
| network only where nothing was measured (`fill_only`) | 2.0 / 11.0 / 87 % | 2.8 / 14.3 / 78 % |

Compare the last two again with the fully trained network.

## Before the real robot

`CameraCfg` in `depth2map/config.py` holds the intrinsics and the mount of the camera: a D435, 33 cm ahead of and 8 cm
above the base origin, 20 degrees down. Set your own values and train again.

## What differs from AME-2

- Robot and camera: Go2 with one D435. The local grid is 48x32 cells of 4 cm, 0.28 to 2.20 m ahead of the base.
- The gate starts at the measurement where there is one. In a short test on equal data that was clearly better.
- Channels (24, 48, 96), AdamW, learning rate and batch size are choices of this code. The paper does not give them.
- A cell that was measured once is only replaced by a measurement, not by a guess of the network. See the table below.
- Every map cell looks up its value in the local grid, so a rotated grid leaves no holes.

## Sources

Written from the paper. The code of `ame2_minimal` is GPL-3 and was not used.

- Camera intrinsics, mount and stereo shadow: `sensors2heightmap-isaaclab`, IIT DLS Lab, BSD-3-Clause.
- Noise on depth edges and blobs without depth: after `SuperVisualMimic`, Apache-2.0, itself after PHP. Changed: edges are
  found in the inverse depth, so that ground at a shallow angle is not taken for one.

Their licences are in `licenses/`.
