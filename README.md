<div align="center">

# Walk These Ways on Go2

**Behavior-conditioned quadruped locomotion with PPO and concurrent state estimation.**

[![English](https://img.shields.io/badge/English-selected-2563eb)](README.md)
[![简体中文](https://img.shields.io/badge/简体中文-切换语言-64748b)](README.zh-CN.md)

[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![Simulator](https://img.shields.io/badge/Simulator-Isaac_Gym_Preview_4-76b900)](#installation)
[![Robot](https://img.shields.io/badge/Robot-Unitree_Go2-334155)](resources/robots/go2/SOURCE.json)

[Paper](https://proceedings.mlr.press/v205/margolis23a.html) · [Installation](#installation) · [Training](#training) · [Gamepad](#gamepad-control) · [Evaluation](#evaluation)

</div>

An independent implementation of **Walk These Ways** for the **Unitree Go2**, referencing the original [WTW](https://github.com/Improbable-AI/walk-these-ways) and [WTW-Go2](https://github.com/Teddy-Liao/walk-these-ways-go2) projects. A single policy follows velocity commands while exposing gait, cadence, posture, foot clearance, and stance controls in simulation.

<!-- Simulation media: place images/GIFs in assets/ and replace this comment.
Example: ![Go2 locomotion in Isaac Gym](assets/simulation.gif)
For an MP4, upload it to a GitHub issue/PR or README editor and paste its
GitHub-hosted video URL here. This avoids committing large video files.
-->

## Features

- **Parallel GPU simulation** with Isaac Gym Preview 4 and PhysX.
- **PPO + CSE**: an MLP estimates privileged environment parameters from 30 frames of proprioceptive history; the actor uses the history and estimates.
- **Four gait command categories**: `pronk`, `trot`, `pace`, and `bound`, with a performance-based command curriculum for each category.
- **Behavior controls** for gait frequency, foot clearance, body height and pitch, stance width, and stance length.
- **Interactive replay** with a Linux gamepad, live HUD, horizontal camera following, mouse orbit, and zoom.
- **Parallel evaluation** across commands and initial states, exporting tracking data and per-environment summaries.

Gait labels follow the reference implementation's category mapping. In the current phase convention, `pace` produces front/rear pairing and `bound` produces same-side pairing; these two labels differ from conventional gait names.

## Installation

### Requirements

- Linux x86-64 host, NVIDIA GPU and driver, Docker, and NVIDIA Container Toolkit.
- NVIDIA **Isaac Gym Preview 4**, downloaded separately after accepting NVIDIA's license.
- An X11 display or XWayland for the viewer and HUD; an evdev-compatible gamepad is optional.

The repository provides a Docker build for the RTX 5070 Ti / SM120: Ubuntu 22.04 container, Python 3.8, CUDA 12.8, and a patched source build of PyTorch 2.3.1. The host can run Ubuntu 24.04.

### 1. Get the repository and pinned RSL-RL source

```bash
git clone https://github.com/CanggouBaiyun/walk-these-ways-go2.git
cd walk-these-ways-go2

git clone https://github.com/leggedrobotics/rsl_rl.git references/rsl_rl
git -C references/rsl_rl checkout --detach 2ad79cf0caa85b91721abfe358105f869a784121
```

The training entry points load this pinned **RSL-RL v1.0.2** source directly. A different installed RSL-RL version is not a substitute.

### 2. Supply Isaac Gym

Extract the official package so that this file exists:

```text
downloads/IsaacGym_Preview_4_Package/isaacgym/python/setup.py
```

Download access: [NVIDIA Isaac Gym](https://developer.nvidia.com/isaac-gym). The package is not included in this repository.

### 3. Build the Docker environment

```bash
sudo bash docker/check_gpu.sh
sudo bash docker/build_toolchain.sh
sudo bash docker/build_pytorch.sh
sudo bash docker/build_isaacgym.sh
```

The PyTorch step compiles from source and can take substantial time. Once the images exist, training and replay reuse them. For a different Isaac Gym extraction path, pass `WTW_ISAACGYM_DIR=/absolute/path/to/isaacgym` to the final build script.

### Editor imports

The simulation dependencies live inside Docker. For VS Code, install **Dev Containers**, then run **Dev Containers: Reopen in Container** after building the image. This requires Docker access from VS Code's user account. The included configuration selects `/opt/conda/bin/python`; `pyrightconfig.json` adds the pinned RSL-RL and Isaac Gym source paths.

For host-side editing, select a Python interpreter with PyTorch, NumPy, SciPy, and Pillow installed. The optional MuJoCo model checks also need `mujoco` (`pip install -e '.[model-check]'`). Host-side import resolution is for editing; the training runtime remains the Docker image. Run the Docker launch scripts below from a **host terminal**.

## Training

Run commands from the repository root:

```bash
sudo bash docker/train.sh --num-envs 4096 --iterations 3000
```

Outputs are written to `outputs/go2_ppo/<run>/`:

| File | Contents |
|---|---|
| `config.json` | Environment, network, and training configuration |
| `metrics.csv` | Training metrics |
| `model_<iteration>.pt` | Model, optimizer, and curriculum state |

Resume for **another** 3000 iterations using the saved configuration:

```bash
sudo bash docker/train.sh \
  --resume outputs/go2_ppo/<run>/model_3000.pt \
  --iterations 3000
```

Environment settings: [go2_config.py](go2_gym/envs/go2/go2_config.py). Network and PPO settings: [config.py](go2_gym_learn/ppo_cse/config.py). Checkpoints must use the current `wtw-go2-native-v1` observation/action convention. Locally trained policies are not bundled with the repository.

## Simulation replay

Replace `<run>` with your training run directory:

```bash
sudo --preserve-env=DISPLAY,XAUTHORITY bash docker/play.sh \
  --checkpoint outputs/go2_ppo/<run>/model_3000.pt \
  --gait trot --vx 0.6 --vy 0.0 --yaw-rate 0.0 --seconds 30
```

`DISPLAY` and `XAUTHORITY` must point to a working host X11 session. The camera follows horizontal motion without following body bounce. **Right-drag** to orbit and use the **scroll wheel** to zoom. Pass `--no-hud` to hide the overlay.

Additional behavior overrides:

```text
--frequency 3.0          --footswing-height 0.08
--body-height-offset 0  --body-pitch 0
--stance-width 0.25     --stance-length 0.40
```

Body height is an offset from the saved reference height; pitch is in radians. Commands should stay within the checkpoint's trained ranges. Configured curriculum limits do not imply that a policy has mastered the entire range.

## Gamepad control

Connect the controller to the **host** via Bluetooth or USB. The GameSir T4N Lite has been used through its Xbox-compatible Bluetooth interface. ROS 2 is not required for this simulation input path.

```bash
python3 go2_gym/utils/gamepad.py --list

sudo --preserve-env=DISPLAY,XAUTHORITY bash docker/play.sh \
  --checkpoint outputs/go2_ppo/<run>/model_3000.pt \
  --gamepad --gait trot \
  --gamepad-max-vx 1.0 --gamepad-max-vy 0.6 --gamepad-max-yaw-rate 1.0
```

With multiple controllers, add `--gamepad-device /dev/input/eventX` using the path reported by `--list`.

| Control | Action |
|---|---|
| Left stick up/down | Forward/backward velocity |
| Left stick left/right | Lateral velocity |
| Right stick left/right | Yaw rate |
| D-pad ↑ / → / ↓ / ← | `trot` / `pace` / `bound` / `pronk` |
| X | Cycle width → frequency → foot lift → body height → pitch → stance length |
| LB / RB | Decrease / increase the selected parameter |
| A / B | Decrease / increase frequency by 0.1 Hz |
| Y | Reset the robot while preserving behavior commands |

The HUD shows the commands, measured motion, gait, and selected parameter. Gamepad mode runs until the viewer closes, with automatic reset and episode timeout disabled. The table uses Xbox button names; mappings can be overridden with `--gamepad-*-button` options. Adjustable parameters depend on the checkpoint's saved training configuration.

## Evaluation

Evaluate all trained gait categories with command probes, mixed commands, and repeated initial conditions:

```bash
sudo bash docker/play.sh \
  --checkpoint outputs/go2_ppo/<run>/model_3000.pt \
  --evaluate --headless --seconds 15 \
  --eval-repeats 3 --eval-random 8
```

Results are saved under `outputs/eval_<checkpoint>_<timestamp>/` as `summary.csv`, `tracking.csv`, and `manifest.json`. Metrics include velocity tracking errors, heading and lateral drift, survival, and behavior measurements. The sweep probes the configured range, including commands the curriculum may not yet have reached. Check `manifest.json` to confirm the evaluation completed.

## Repository layout

```text
go2_gym/          Simulation environment, rewards, curriculum, wrappers, utilities
go2_gym_learn/    PPO/CSE networks, learning algorithm, and runner
go2_gym_deploy/   Reserved package for hardware deployment
scripts/         Training, replay, model preparation, and checks
docker/          Container builds and launch scripts
resources/       Go2 descriptions, meshes, and actuator model
assets/          README images and simulation media
licenses/        Third-party code notices
```

Detailed implementation notes and source comparisons are kept in [REPRODUCTION.md](REPRODUCTION.md).

## Acknowledgements and citation

This project builds on the methods and open-source resources of [Walk These Ways](https://github.com/Improbable-AI/walk-these-ways), [WTW-Go2](https://github.com/Teddy-Liao/walk-these-ways-go2), [RSL-RL](https://github.com/leggedrobotics/rsl_rl), and [Unitree](https://github.com/unitreerobotics). Robot resource provenance is recorded in [SOURCE.json](resources/robots/go2/SOURCE.json).

For the original method, please cite:

```bibtex
@inproceedings{margolis2023walk,
  title     = {Walk These Ways: Tuning Robot Control for Generalization with Multiplicity of Behavior},
  author    = {Margolis, Gabriel B. and Agrawal, Pulkit},
  booktitle = {Proceedings of The 6th Conference on Robot Learning},
  volume    = {205},
  pages     = {22--31},
  year      = {2023},
  publisher = {PMLR},
  url       = {https://proceedings.mlr.press/v205/margolis23a.html}
}
```

## License

Project code is released under the [MIT License](LICENSE). Third-party code and assets retain their respective licenses; see [third-party notices](licenses/NOTICE), [RSL-RL](licenses/rsl_rl), [legged_gym](licenses/legged_gym), the [actuator model license](resources/actuator_nets/LICENSE), and the Go2 [model](resources/robots/go2/LICENSE) / [URDF and mesh](resources/robots/go2/LICENSE.unitree_ros) licenses. Isaac Gym must be obtained separately under NVIDIA's license.
