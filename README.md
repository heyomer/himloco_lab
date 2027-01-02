# HimLoco Lab

## Project Overview

This project ports **HimLoco** from **IsaacGym** to **Isaac Lab**.

HimLoco is a reinforcement learning-based quadruped robot gait controller with a dual-network architecture. Through this project, you can train, export, and deploy HimLoco policies in the Isaac Lab environment.

## Project Structure

```
himloco_lab/
├── scripts/                          # Script files
│   ├── himloco_rsl_rl/
│   │   ├── train.py                  # Training script
│   │   ├── play.py                   # Batch inference and policy export
│   │   ├── play_interactive.py       # Interactive control script
│   │   └── cli_args.py               
│   ├── list_envs.py                  # List available environments
│   ├── zero_agent.py                 
│   └── random_agent.py               
│
├── source/himloco_lab/               # Main source code
│   └── himloco_lab/
│       ├── tasks/                    # Task definitions
│       │   └── locomotion/
│       │       ├── mdp/              # Observations, actions, rewards, terminations
│       │       └── robots/go2/       # Training configuration
│       │
│       ├── rsl_rl/                   # HimLoco algorithm implementation
│       │   ├── config/               # Algorithm configuration
│       │   ├── modules/              # HIMActorCritic, HIMEstimator networks
│       │   ├── algorithms/           # HIMOnPolicyRunner training logic
│       │   ├── wrappers/             # HimlocoVecEnvWrapper environment adapter for IsaacLab
│       │   └── env/                  # VecEnv interface
│       │
│       ├── utils/                    # Utility functions
│       │   └── export_policy.py      # JIT and ONNX export tools
│       │
│       └── assets/                   # Asset files
│           └── unitree/              # Unitree Go2 URDF and configuration
│
├── deploy/                           # Robot deployment code
│   └── robots/go2/                   # Go2 controller implementation
│
└── README.md                         # This file
```

## Algorithm Overview
[HimLoco](https://github.com/InternRobotics/HIMLoco/blob/main/projects/himloco/README.md)
![HimLoco](https://github.com/InternRobotics/HIMLoco/blob/main/assets/overview.jpeg)

## 📚 Installation Guide

### 1. Install Isaac Lab

Follow the [official installation guide](https://isaac-sim.github.io/IsaacLab/main/source/setup/installation/pip_installation.html) to install Isaac Lab.
We recommend using the pip installation method.

### 2. Clone This Repository

Clone this repository into a separate directory outside of Isaac Lab:

```bash
git clone https://github.com/IsaacZH/himloco_lab.git
cd himloco_lab
```

### 3. Install HimLoco Lab

```bash
python -m pip install -e source/himloco_lab
```
### 4. Download unitree robot description files

  *Method 1: Using USD Files*
  - Download unitree usd files from [unitree_model](https://huggingface.co/datasets/unitreerobotics/unitree_model/tree/main), keeping folder structure
    ```bash
    git clone https://huggingface.co/datasets/unitreerobotics/unitree_model
    ```
  - Config `UNITREE_MODEL_DIR` in `source/himloco_lab/himloco_lab/assets/robots/unitree.py`.

    ```bash
    UNITREE_MODEL_DIR = "</home/user/projects/unitree_usd>"
    ```

  *Method 2: Using URDF Files [Recommended]* Only for Isaacsim >= 5.0
  -  Download unitree robot urdf files from [unitree_ros](https://github.com/unitreerobotics/unitree_ros)
      ```
      git clone https://github.com/unitreerobotics/unitree_ros.git
      ```
  - Config `UNITREE_ROS_DIR` in `source/himloco_lab/himloco_lab/assets/robots/unitree.py`.
    ```bash
    UNITREE_ROS_DIR = "</home/user/projects/unitree_ros/unitree_ros>"
    ```
  - [Optional]: change *robot_cfg.spawn* if you want to use urdf/usd files

## Quick Start

### Train Policy

Train a HimLoco policy on Unitree Go2:

```bash
python scripts/himloco_rsl_rl/train.py --task Unitree-Go2-Velocity --headless
```

Differences of this branch from the original `himloco_lab` (experiment `h01`):

- **Commands:** standing, turning in place, walking towards a heading, walking in circles and omnidirectional walking (30 % of the commands), each for 4 to 8 s. The vx and yaw limits rise separately, once the robots keep up on easy terrain.
- **Terrain:** 15 types in 40 columns, six of them flat. Stairs have a random step width of 20 to 40 cm and at most 42 degrees.
- **Rewards:** linear penalties for speed errors, a penalty for falls, stronger penalties for body motion on flat ground, foot lift of at least 3 cm above the highest ground passed, soft landing, low impact force, penalties for hard landings that grow from iteration 2,000 to 4,000, even air and contact times, feet close to their default place on flat ground, four feet on the ground while standing, default pose while standing on flat ground, hips close to zero with more freedom for sideways walking and turning.
- **Robot:** default pose with vertical hips and the base at 0.349 m, the motor model of e24 in unitree_rl_lab (Kp 25, Kd 1.5, friction and armature after IIT's measurements on a real Go2) with the higher torque limit of the calves (44.9 N m), command delay of 0 or 5 ms.
- **Randomization:** friction, base and leg masses, center of mass, gains, joint friction and armature, start heading, start speed and start angles, pushes with rotation, and joint angle and gravity sensors that are slightly off for a whole episode.
- **Estimator:** also predicts height above the ground, contact and vertical speed of the feet, 31 outputs in total.
- **Symmetry:** every PPO and estimator batch also contains its left-right mirror image.

The path of the robot files can be set without editing the code: `export UNITREE_ROS_DIR=/path/to/unitree_ros`.

### Train the Policy with a Map (p01)

The task `Unitree-Go2-Perceptive` continues the blind policy on stairs, gaps, beams and stepping stones. It needs the blind
policy and the pre-trained map encoder, see [depth2map](depth2map/README.md). The design is in [PLAN.md](depth2map/PLAN.md).

```bash
python scripts/himloco_rsl_rl/train.py --task Unitree-Go2-Perceptive --headless --run_name p01 \
  --blind <v2 run>/model_10999.pt --map_encoder depth2map/logs/<map_encoder run>/model.pt
```

- For the first 150 iterations only the critic learns, so the robot still walks as before (`Policy/critic_only`).
- `Footholds/landing_error_cm` shows whether the map is understood, `Curriculum/terrain_levels/stones`, `gaps` and `beams`
  whether it is used. `Diagnostics/steppable_landings` is the share of the steps on good ground.
- One robot in five gets no map. The others get the true map with errors.
- If the GPU runs out of memory, use `agent.algorithm.micro_batch=4096`. The result stays the same.
- Continue a run with `--resume --load_run <run>`. Then `--blind` and `--map_encoder` are not needed.

**p02** starts from p01 with new terrain and a corrected rule for steppable ground:

```bash
python scripts/himloco_rsl_rl/train.py --task Unitree-Go2-Perceptive --headless --run_name p02 \
  --start_from logs/himloco_rsl_rl/go2_perceptive/<p01 run>/model_9999.pt --max_iterations 3000
```

- The old rule for steppable ground only asked whether the ground is level, so the floor of every hole wider than 8 cm
  counted as steppable. Now it never does.
- Holes cover 40 % of the terrain instead of 25 %, with smaller steps between the levels. The hardest level has gaps of
  30 cm, beams with gaps of 20 cm and stones with gaps of 18 cm, so the levels cannot be compared with those of p01.
- For the first 50 iterations only the critic learns. The entropy bonus is half as large.

**p03** starts from p02 in the same way, with `--run_name p03 --start_from <p02 run>/model_*.pt`. The robots on terrain with
holes (40 %) get settings that fit it. All other terrain keeps those of the blind policy.

| On gaps, beams and stones | before | p03 |
|---|---|---|
| Walking towards a heading | 30 % of the commands, any direction, 0.1 to 1.5 m/s | 70 %, within 46 degrees, 0.3 to 1.0 m/s |
| Turning in place | 20 %, up to 2 rad/s | 5 %, up to 1 rad/s |
| Backwards, sideways, diagonal | 30 % | 10 % |
| Pushes | up to 1.0 m/s | up to 0.3 m/s |
| Default pose while standing | -3.5 per rad | -0.1 per rad |
| Free hip angle | 0.05 rad | 0.25 rad |
| Robots without a map | 20 %, as everywhere | none |

**The terrain of p01, p02 and p03 was not sorted.** `curriculum` was off in the terrain of the perceptive task, so every tile
had a random type and difficulty. The terrain levels of these runs mean nothing, the settings for holes reached robots on
other terrain, and about 40 % of the robots (25 % in p01) were reset as soon as they walked 20 cm down a slope or stairs. The
policies still learned to use the map: in MuJoCo p01 and later cross gaps and beams of every level. Runs from p04 on have the
sorted terrain, and the code refuses to start without it.

**j01** starts from p04 and walks with the map that m03 makes from a simulated depth camera, as on the real robot:

```bash
python scripts/himloco_rsl_rl/train.py --task Unitree-Go2-Perceptive --headless --run_name j01 \
  --start_from logs/himloco_rsl_rl/go2_perceptive/<p04 run>/model_*.pt --camera_map depth2map/logs/<m03 run>/model.pt \
  --max_iterations 3000
```

- Every episode gets either the map of the camera or the true one. The chance of the true map is tanh(standard deviation /
  mean) of the rewards of the last 4096 episodes, as in START (`Map/true_share`). It starts with true maps only.
- One robot in five still gets no map, but never on gaps, beams and stones. There the camera also never fails and sees no
  grass or water, as a robot that cannot see a hole can only fall. Elsewhere it has all the errors of m02.
- m03 does not learn here. START trains both together.
- `Map/falls_holes_camera` and `Map/falls_holes_true` are the falls per episode on terrain with holes, with either map.

**Why do robots fall?** This walks a policy in the training environment for a few minutes, without training, and prints the
falls on gaps, beams and stones by command, level, place, friction and so on. Action noise, pushes, the external force and the
errors of the map are each off for one half of the robots. It saves `falls.txt` and `falls.json` next to the model.

```bash
python scripts/himloco_rsl_rl/diagnose_falls.py --checkpoint logs/himloco_rsl_rl/go2_perceptive/<run>/model_*.pt --headless
```

The first gap around the start platform of the stones was up to 23 cm wide on levels 4 to 6, and is not wider than the
other gaps now.

### Inference and Playback

Run a trained policy for batch inference:

```bash
python scripts/himloco_rsl_rl/play.py --task Unitree-Go2-Velocity-Play
```

### Interactive Control

Use keyboard to control the robot in real-time in IsaacLab:

```bash
# Launch interactive control
python scripts/himloco_rsl_rl/play_interactive.py --task Unitree-Go2-Velocity-Play

# Keyboard controls:
#   Numpad 8 / ↑   : Move forward
#   Numpad 2 / ↓   : Move backward
#   Numpad 4 / ←   : Strafe right
#   Numpad 6 / →   : Strafe left
#   Numpad 7 / Z   : Rotate counter-clockwise
#   Numpad 9 / X   : Rotate clockwise
```

### Model Export

Export trained models for deployment:

```bash
python scripts/himloco_rsl_rl/play.py --task Unitree-Go2-Velocity-Play 
```

The script generates files in the log directory, including:
- `policy.pt` - TorchScript JIT model (single file deployment)
- `encoder.onnx` & `policy.onnx` - ONNX format (separate models)

A policy with a map is exported on its own. This needs neither Isaac Lab nor a GPU:

```bash
python depth2map/scripts/export_policy.py logs/himloco_rsl_rl/go2_perceptive/<run>/model_3000.pt
```

It writes `exported/policy_map.pt` next to the checkpoint, for the branch `perceptive-deploy` of `unitree_rl_lab`. The file also
returns what the map encoder says, and the branch `perceptive-policy` of `unitree_mujoco` draws it.

## Deployment Guide

After model training, you need to verify the trained policy in Mujoco (Sim2Sim) to test model performance.
Only then can you proceed to real robot deployment (Sim2Real).

### Environment Setup

```bash
# Install dependencies
sudo apt install -y libyaml-cpp-dev libboost-all-dev libeigen3-dev libspdlog-dev libfmt-dev

# Install unitree_sdk2
git clone git@github.com:unitreerobotics/unitree_sdk2.git
cd unitree_sdk2
mkdir build && cd build
cmake .. -DBUILD_EXAMPLES=OFF # Install to /usr/local directory
sudo make install
# Compile the robot_controller
cd himloco_lab/deploy/robots/go2 
mkdir build && cd build
cmake .. && make
```

### Sim2Sim

Install [unitree_mujoco](https://github.com/unitreerobotics/unitree_mujoco?tab=readme-ov-file#installation).

- Set the `robot` at `/simulate/config.yaml` to go2
- Set `domain_id` to 0
- Set `enable_elastic_hand` to 1
- Set `use_joystck` to 1.

Launch Mujoco simulation environment:
```bash
cd unitree_mujoco/simulate/build
./unitree_mujoco
```

Launch the controller:

```bash
cd himloco_lab/deploy/robots/go2/build
./go2_ctrl
```

### Sim2Real

You can use this program to directly control the real robot, but make sure the robot's motion controller is disabled.

```bash
./go2_ctrl --network eth0 # eth0 is the network interface name.
```

## 📝 TODO List
- \[x\] deploy on real robot and mujoco
- \[x\] deploy on jetson
- \[ \] migrate to latest rsl_rl version

## 🔗 References

- [HimLoco](https://github.com/RoboLoco/HimLoco)
- [Isaac Lab](https://isaac-sim.github.io/IsaacLab/)
- [unitree_rl_lab](https://github.com/unitreerobotics/unitree_rl_lab)
