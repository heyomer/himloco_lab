# depth2map

Terrain height map of the Go2 from a depth camera, after the neural mapping of AME-2 (arXiv 2601.08485).

```
depth image -> points -> highest point per 4 cm cell -> network: height and variance -> map around the robot -> 33x21 heights for the policy
                                                        (m01)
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

## Train two estimators and their selector (m02)

```
depth image -> m01 -> camera estimator (GRU) -> the surface that the camera sees ----\
joints, IMU, last action, command -> blind estimator (GRU) -> the ground at the feet --> selector (GRU) -> map and trust
```

- The blind policy walks in Isaac Lab and does not learn. There is no reward: the true ground is known in simulation.
- Every robot gets its own trouble: grass of 5 to 30 cm that hides the ground, water that looks like a hole, a camera
  that fails for some seconds or was moved. The physics stays the same, so grass does not slow the legs down yet.
- The camera estimator learns what the camera sees, also the top of the grass. The blind one learns the real ground. The
  selector gives every point of the map a trust in the camera between 0 and 1. It learns from the real ground alone.
- A foot below the surface that the camera saw, but without contact, shows the mistake before the foot has landed.
- The map has 33x21 points, 5 cm apart, in the order of the height scan of Isaac Lab.

```bash
cd depth2map
python scripts/train_fusion.py --map logs/<m01 run>/model.pt --policy <v2 run>/model_10999.pt --headless
```

`--num_envs 512` or `--minibatches 8` need less GPU memory. The run prints the errors in cm near the robot and ahead of
it, for the camera, for the legs and for both together, and how fast the trust falls at the first step into grass.
`model.pt` also holds the network of m01.

Without Isaac Lab, on walks of the same policy in MuJoCo:

```bash
python scripts/record_walks.py <run>/exported/policy.pt --scene <unitree_mujoco>/unitree_robots/go2/scene_himloco.xml --walks 192 --seconds 30 --out train.npz
python scripts/record_walks.py <run>/exported/policy.pt --scene <unitree_mujoco>/unitree_robots/go2/scene_himloco.xml --seed 2 --out test.npz
python scripts/train_fusion.py --map logs/<m01 run>/model.pt --walks train.npz --test test.npz
```

A small run on a CPU, 600 updates of 4 minibatches with 96 minutes of walking of v2 in MuJoCo, tested on other walks over
the same terrain. Mean error in cm, near the robot / more than 0.3 m ahead of it:

| camera sees | camera estimator | blind estimator | both, selected | trust in the camera, % |
|---|---|---|---|---|
| the ground | 2.3 / 2.3 | 2.5 / 4.1 | 1.8 / 2.4 | 28 / 89 |
| grass | 17.7 / 17.6 | 1.6 / 3.1 | 1.6 / 2.8 | 2 / 9 |
| water | 12.1 / 12.7 | 2.2 / 4.2 | 2.3 / 4.3 | 3 / 12 |
| failed camera | 2.4 / 2.3 | 1.6 / 2.4 | 1.5 / 2.6 | 6 / 36 |

## Continue m02 for the first step into grass

```bash
python scripts/train_fusion.py --resume logs/<m02 run>/model.pt --map logs/<m01 run>/model.pt \
  --policy <v2 run>/model_10999.pt --iterations 1500 --learning_rate 5e-4 --run_name m02b --headless
```

- The half second after the first step into grass counts five times for the selector, and the grass has more borders.
- A small U-Net, the second stage of START, corrects the selected map (`sharp`).

The run of 3000 iterations in Isaac Lab, and the same model after 300 more on recorded walks in MuJoCo, tested on 263 first
steps into grass on other walks over the same terrain. The camera ahead was wrong by 14 to 15 cm.

| | before | after 40 ms | after 480 ms |
|---|---|---|---|
| no trust in the camera, old / continued | 74 % / 84 % | 83 % / 90 % | 89 % / 92 % |
| error of the map ahead, old / continued | 5.0 / 4.0 cm | 4.0 / 3.4 cm | 3.8 / 3.6 cm |

Both suspect most of the grass before a foot is in it, as the simulated grass looks rough. Real grass may look different.
On clean ground the error fell from 3.0 / 3.5 to 2.0 / 2.2 cm and to 1.8 / 1.9 cm with the U-Net, but the walks and the
terrain of this test are closer to the additional training than to that in Isaac Lab. At edges the U-Net changed nothing
(6.2 cm).

## Train m02 on terrain with holes (m03)

The first m02 remembers what the camera saw in one vector. That was enough for stairs, but not for holes: eight rounds over
100 minutes of walking on gaps, beams and stones did not bring the robots across. Now the memory is a grid on the ground
(`grid_memory.py`). The robot moves over it with the motion of the feet that stand (`velocity_from_feet` in `robot.py`), and a
small network decides for every cell what to take from a new image. `--vector_memory` brings the old one back.

The robots walk with a policy that gets the true map, as a blind one does not get across holes:

```bash
python scripts/train_fusion.py --map logs/<m01 run>/model.pt --resume logs/<m02 run>/model.pt \
  --policy ../logs/himloco_rsl_rl/go2_perceptive/<run>/model_*.pt --minibatches 8 --run_name m03 --headless
```

- The blind estimator, the selector and m01 come from m02. Only the grid and the U-Net start anew. The old parts learn ten
  times more slowly, because the grid depends on the motion that they feel.
- The velocity of the blind estimator only fills in while no foot stands. At first it moved the robot over the grid alone,
  but in MuJoCo it was always about 2 cm/s too fast, which moved the edges of the holes. An m03 from before this change
  needs no new training.
- `drift` is the error of the blind velocity after half a second, added up. The evaluation prints the error of the motion
  over the grid after one second, and how much of it always points forward.
- `deep ground found` is the share of the points more than 15 cm below the feet that the map also shows that deep.

## Use the map while the robot walks

`scripts/run_map.py` gets depth images and the measurements of the policy over DDS and sends the map to `go2_ctrl`, 50 times
per second on one CPU core. The branch `perceptive-policy` of `unitree_mujoco` simulates the camera and shows the error.

```bash
python scripts/run_map.py logs/<m02 run>/model.pt                   # the memory of m02
python scripts/run_map.py logs/<m02 run>/model.pt --method fusion   # m01 and the rules of AME-2, needs the position
```

How many of 12 robots crossed the terrain with the policy p03b `model_1500` at 0.6 m/s, in MuJoCo:

| map | gaps, level 2 / 5 / 9 | beams | stones |
|---|---|---|---|
| true ground, level 5 | 100 % | 100 % | 100 % |
| m02 (trained without holes), level 5 | 0 % | 0 % | 0 % |
| fusion | 92 / 92 / 67 % | 75 / 58 / 0 % | 100 / 100 / 92 % |
| fusion, position drifts by 3 % of the way | 75 / 75 / 58 % | 75 / 50 / 0 % | 92 / 58 / 33 % |

m02 has never seen a hole and shows 0 to 4 % of them, although m01 finds 52 to 93 % in a single image. See above for the
training on terrain with holes.

## Train the map encoder and the footholds before p01

The policy of p01 will get a summary of the map, the ground around its feet, and for every foot where it is going to land
and where it could land safely. These parts learn from the walks of the blind policy first, so that PPO does not have to
teach them to read a map. There is no camera in this step: the true map gets errors like those of m02.

```bash
python scripts/pretrain_map_encoder.py --policy <v2 run>/model_10999.pt --headless
```

- **Landing:** the label is the place where the foot really lands. It follows the commanded speed, which is an input.
- **Steppable:** the ground 4 cm away differs by less than 3 cm in all directions. This rules out edges and steep slopes.

A small run on a CPU with recorded walks of v2 (96 minutes, 10 passes), tested on other walks over the same terrain:

| | network | default place of the foot | default place moved with the speed |
|---|---|---|---|
| error of the next landing point | 4.5 cm | 19.4 cm | 7.1 cm |
| 0.1 to 0.3 s before the landing | 3.3 cm | | |

It finds 99 % of the steppable points and 87 % of the others. In the last 40 ms the network cannot always tell whether the
foot has landed, and then gives the step after. The blind policy v2 put 6 % of its steps on ground that is not steppable
by the rule above. Next to 98 % of these steps, the best point that the network offers was safe.

The next steps (p01 and j01) are in [PLAN.md](PLAN.md).

## Try the map on a recorded walk with fixed rules

```bash
python scripts/evaluate_walk.py logs/<run>/model.pt --log <walk>.csv --scene <unitree_mujoco>/unitree_robots/go2/scene_stairs.xml --plot walk.png
```

The walk is a log of `--eval-test stairs` from `heyomer/unitree_mujoco`, branch `turn-and-stairs-tests`. Add
`--drift 0.02` for an odometry that drifts 2 cm per metre on every axis.

`python scripts/export.py logs/<run>/model.pt` writes ONNX and TorchScript for the robot.

### First numbers

Made with a camera tilt of 20 degrees and 15 images per second.

A small network (193,000 parameters, a quarter of the pixels, 500,000 frames on a CPU instead of 54 million) on an
18.9 m stairs walk with steps of 8, 13 and 18 cm. Mean of three camera errors, no odometry drift, error in cm:

| map | in front: mean / P95 / share below 3 cm | under the body |
|---|---|---|
| points only | 3.3 / 16.2 / 84 % | 4.7 / 19.0 / 75 % |
| network, rule of AME-2 (one run, no camera mount error) | 3.5 / 10.7 / 58 % | 5.1 / 13.9 / 40 % |
| network, measured cells kept | 2.6 / 9.5 / 76 % | 3.1 / 12.3 / 72 % |
| network only where nothing was measured (`fill_only`) | 1.9 / 10.5 / 87 % | 2.8 / 14.0 / 78 % |

Compare the last two again with the fully trained network.

## Comparison with ame2_minimal

`ame2_minimal` is the repository of the author of AME-2. It has the map fusion and a trained lidar network for the G1, but
not yet the training code of the network. This runs its fusion, unchanged, next to ours with the same images and network:

```bash
git clone https://github.com/leggedrobotics/ame2_minimal
python scripts/compare_fusion.py logs/<run>/model.pt --ame2 ame2_minimal
```

Same small network and tilt of 20 degrees, 32 robots on each of the 13 kinds of terrain, error in cm:

| map | mean | P95 | share below 3 cm | flat | edges |
|---|---|---|---|---|---|
| points only | 8.0 | 67.8 | 85 % | 5.4 | 16.5 |
| our version of the rule of AME-2 | 6.1 | 27.9 | 66 % | 4.4 | 11.5 |
| ame2_minimal, paper map | 5.9 | 28.6 | 68 % | 4.2 | 11.5 |
| ame2_minimal, paper map, soft export | 5.5 | 27.9 | 74 % | 3.8 | 11.1 |
| ame2_minimal, lidar map, soft export | 6.4 | 36.5 | 70 % | 4.5 | 12.4 |
| ours, network | 5.0 | 26.1 | 83 % | 3.3 | 10.3 |
| ours, `fill_only` | 5.0 | 29.0 | 86 % | 3.2 | 10.6 |

The lidar map is made for a sensor that sees all around the robot and for a network that marks holes. It is listed for
completeness, not as a judgement of it. Most of our gain comes from `keep_measured`. From ame2_minimal we took the idea of
the soft export, computed only at the points that the policy asks for.

The published network of `ame2_minimal` is a file of 153 kB. A network of 34,000 parameters (`--channels 8 16 24`) was
nearly as good here as one of 193,000: mean 5.0 instead of 4.7 cm with `fill_only`, 13.2 instead of 11.6 cm in cells
without a measurement, at half the time. Both saw only 500,000 frames. The size matters once the map runs inside the
training of the policy, for thousands of robots at a time.

## Before the real robot

`CameraCfg` in `depth2map/config.py` holds the intrinsics and the mount of the camera: a D435, 33 cm ahead of and 8 cm
above the base origin, 30 degrees down.

In training the tilt differs by up to 5 degrees from image to image, and the projection knows it. A tilt from 25 to 35 degrees
therefore needs no new training: measure it and pass it to `load_checkpoint(path, device, pitch=...)`, in radians. On top of
that come errors that the projection does not know: 1 cm on every axis and 1 degree. For another position, lens or tilt set your
own values and train again.

The tilt was chosen before a camera was mounted, from published work with small quadrupeds:

| work | robot | tilt downwards |
|---|---|---|
| PROOF (arXiv 2611.18305), D435 at (0.335, 0.015, 0.088) m | Go2 | 30 deg, randomized by 8 deg |
| mixture of experts (arXiv 2604.19344) | Go2 | 23 deg |
| Robot Parkour Learning, public code | Go2 | 21 to 25 deg |
| Robot Parkour Learning, public code | Go1 | 29 to 31 deg |
| Keeping Jerk in Check (arXiv 2606.19633) | Go1 | about 30 deg |
| Robot Parkour Learning, public code | A1 | 0 to 5 deg |
| Extreme Parkour, public code | A1 | -5 to 5 deg |

START and PIE (both Lite3) do not give their angle. Our own check in simulation: share of the cells with a measurement in a 0.6 m wide strip
on random terrain, and mean error of the map from the points alone on the 19 m stairs walk of the h01 policy at 10 Hz:

| tilt | 0.5-0.8 m ahead | 0.8-1.2 m | 1.2-1.6 m | error in front | under the body | behind |
|---|---|---|---|---|---|---|
| 20 deg | 35 % | 73 % | 52 % | 3.3 cm | 3.4 cm | 3.5 cm |
| **30 deg** | 59 % | 74 % | 52 % | 2.0 cm | 2.0 cm | 2.5 cm |
| 40 deg | 74 % | 73 % | 49 % | 1.9 cm | 1.9 cm | 1.8 cm |
| 45 deg | 77 % | 70 % | 43 % | 1.8 cm | 2.0 cm | 1.9 cm |

## What differs from AME-2

- Robot and camera: Go2 with one D435. The local grid is 48x32 cells of 4 cm, 0.28 to 2.20 m ahead of the base.
- The gate starts at the measurement where there is one. In a short test on equal data that was clearly better.
- Channels (24, 48, 96), AdamW, learning rate and batch size are choices of this code. The paper does not give them.
- A cell that was measured once is only replaced by a measurement, not by a guess of the network. See the table below.
- Every map cell looks up its value in the local grid, so a rotated grid leaves no holes.

## Sources

Written from the paper. The idea of the soft export is from `ame2_minimal`. That repository is GPL-3.0, no code of it is
copied here, and the comparison loads it from your own clone.

- Camera intrinsics, mount and stereo shadow: `sensors2heightmap-isaaclab`, IIT DLS Lab, BSD-3-Clause.
- Noise on depth edges and blobs without depth: after `SuperVisualMimic`, Apache-2.0, itself after PHP. Changed: edges are
  found in the inverse depth, so that ground at a shallow angle is not taken for one.

Their licences are in `licenses/`.
