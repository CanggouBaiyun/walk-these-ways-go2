<div align="center">

# Walk These Ways on Go2

**Behavior-conditioned quadruped locomotion with PPO, concurrent state estimation, and Isaac Gym.**

[![English](https://img.shields.io/badge/English-selected-2563eb)](README.md)
[![简体中文](https://img.shields.io/badge/简体中文-切换语言-64748b)](README.zh-CN.md)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![Simulator](https://img.shields.io/badge/Simulator-Isaac_Gym_Preview_4-76b900)](#installation)
[![Robot](https://img.shields.io/badge/Robot-Unitree_Go2-334155)](resources/robots/go2/SOURCE.json)

[Installation](#installation) · [Training](#training) · [Replay](#simulation-replay) · [Gamepad](#gamepad-control) · [Evaluation](#evaluation) · [TensorBoard](#tensorboard)

</div>

An independent implementation of [Walk These Ways](https://github.com/Improbable-AI/walk-these-ways) for the **Unitree Go2**, referencing the original method and [Teddy-Liao's Go2 implementation](https://github.com/Teddy-Liao/walk-these-ways-go2). The repository includes a vectorized robot environment, PPO/CSE training, a gait-free ablation, interactive replay, and parallel evaluation.

<!-- Add simulation images/GIFs under assets/, for example:
![Go2 locomotion in Isaac Gym](assets/simulation.gif)
For videos, use a GitHub-hosted attachment URL to avoid adding large recordings.
-->

## Features

- **GPU simulation:** parallel Isaac Gym Preview 4 environments with GPU PhysX and the GPU pipeline.
- **Behavior-conditioned motion:** velocity commands, four gait phase patterns, frequency, foot clearance, stance dimensions, body height, and pitch.
- **PPO + CSE:** 30 observation frames feed an estimator for friction and restitution. The actor uses history and estimates; the critic uses history and privileged parameters.
- **Command curriculum and domain randomization:** command resampling, contact materials, base mass, motor strength/offset, gravity, observation noise, and randomized initial states.
- **Two joint controllers:** explicit PD by default, with the reference actuator network available as an option.
- **Interactive replay:** gamepad input, live HUD, optional heading PD, horizontal camera following, mouse orbit, and zoom.
- **Experiment tools:** resumable checkpoints, live TensorBoard export, and parallel command/initial-state evaluation.

### Default training configuration

| Setting | Value |
|---|---|
| Parallel environments | 4096 |
| Joint PD | Kp = 25, Kd = 0.6 |
| Physics / policy interval | 0.005 s / 0.020 s |
| Action delay | 6 physics steps |
| Observation / history | 70 dimensions / 30 frames |
| PPO rollout | 24 policy steps per environment |
| Actor / critic hidden layers | 512, 256, 128; ELU |
| Estimator hidden layers | 256, 128; ELU |
| Flat terrain tile | 5 × 5 m |
| Forward / yaw-rate curriculum limits | ±2.5 m/s / ±2 rad/s |

The curriculum limits describe the configured training domain, not a guaranteed operating envelope. Each run saves its complete configuration; replay and resume use that snapshot.

## Installation

### Requirements

- Linux x86-64, an NVIDIA GPU/driver, Docker, and NVIDIA Container Toolkit.
- **Isaac Gym Preview 4**, obtained separately under NVIDIA's license.
- A working X11/XWayland session for visual replay; an evdev-compatible gamepad is optional.

The supplied build targets the **RTX 5070 Ti / SM120** using Python 3.8, CUDA 12.8, and a source-built **PyTorch 2.3.1+cu128sm120** inside an Ubuntu 22.04 container. The host's Conda environment is separate from this runtime.

### Source and pinned RSL-RL

```bash
git clone --branch baseline https://github.com/CanggouBaiyun/walk-these-ways-go2.git
cd walk-these-ways-go2

git clone https://github.com/leggedrobotics/rsl_rl.git references/rsl_rl
git -C references/rsl_rl checkout --detach 2ad79cf0caa85b91721abfe358105f869a784121
```

The branch name `baseline` is historical: **the default training command now runs behavior-conditioned WTW**. Use `--gait-free` explicitly for the ablation. Entry points import the pinned **RSL-RL v1.0.2** checkout directly.

### Isaac Gym and Docker

Extract the official package to provide:

```text
downloads/IsaacGym_Preview_4_Package/isaacgym/python/setup.py
```

Then run from a host terminal:

```bash
sudo bash docker/check_gpu.sh
sudo bash docker/build_toolchain.sh
sudo bash docker/build_pytorch.sh
sudo bash docker/build_isaacgym.sh
```

The PyTorch build compiles from source. Reuse the resulting `wtw-go2:isaacgym-p4-cu128-py38` image for subsequent runs; do not replace its custom PyTorch with an ordinary wheel. Set `WTW_ISAACGYM_DIR` when using another extraction path. Isaac Gym is available from [NVIDIA](https://developer.nvidia.com/isaac-gym) and is not redistributed here.

For VS Code, **Dev Containers: Reopen in Container** selects `/opt/conda/bin/python`. Host-side editing can use another Python environment with PyTorch, NumPy, SciPy, and Pillow; this does not change the Docker runtime. Optional MuJoCo model inspection requires `pip install -e '.[model-check]'`.

## Training

### Behavior-conditioned WTW

```bash
sudo bash docker/train.sh --num-envs 4096 --iterations 20000
```

PD runs are stored under `outputs/go2_ppo_pd/<run>/`. To start a fresh actuator-network experiment:

```bash
sudo bash docker/train.sh --control-type actuator_net --num-envs 4096 --iterations 20000
```

Actuator-network runs use `outputs/go2_ppo/<run>/`.

### Gait-free ablation

```bash
sudo bash docker/train.sh --gait-free --num-envs 4096 --iterations 20000
```

Outputs use `outputs/go2_gait_free/<run>/`. This mode removes the six augmented auxiliary reward terms from paper Table 1 and masks behavior/clock observation fields. Velocity rewards and fixed auxiliary rewards remain. It is a Go2 ablation of this implementation; zero-padding is an implementation choice rather than a paper requirement. WTW and gait-free checkpoints are not interchangeable for resume.

### Checkpoints and resume

| File | Contents |
|---|---|
| `config.json` | Saved environment, policy, PPO, and launch configuration |
| `metrics.csv` | Training scalars and, for new runs, recording timestamps |
| `model_<iteration>.pt` | Networks, optimizers, iteration, curricula, RNG, and exposed environment/history state |

```bash
sudo bash docker/train.sh \
  --resume outputs/go2_ppo_pd/<run>/model_20000.pt \
  --iterations 5000
```

`--iterations 5000` adds **5000** iterations to the restored iteration. Resume preserves saved settings and copies the retained metric prefix into the new run. New-format checkpoints restore environment/history and random states; older checkpoints lack some of this state. PhysX internal solver/contact caches are not serialized, so GPU continuation is not promised to be bitwise identical. Ctrl+C requests a checkpoint after the current PPO update.

Use `--config-from outputs/go2_ppo_pd/<run>/config.json` to start **from scratch** with a saved configuration. Controller and curriculum-range overrides are for fresh runs. Settings live in [go2_config.py](go2_gym/envs/go2/go2_config.py) and [PPO/CSE config.py](go2_gym_learn/ppo_cse/config.py).

## Simulation replay

```bash
sudo --preserve-env=DISPLAY,XAUTHORITY bash docker/play.sh \
  --checkpoint outputs/go2_ppo_pd/<run>/model_20000.pt \
  --vx 1.0 --vy 0.0 --yaw-rate 0.0 --seconds 30
```

Replace `<run>` with your run directory. `DISPLAY` and `XAUTHORITY` must identify a working host X11 session. The HUD displays commanded/measured motion, posture, and measured foot-contact frequencies. Right-drag to orbit; scroll to zoom. The camera follows horizontal motion at a fixed height. Add `--no-hud` to hide the overlay.

WTW checkpoints support `--gait`, `--frequency`, `--stance-width`, `--stance-length`, `--footswing-height`, `--body-height-offset`, and `--body-pitch`, within saved training ranges. Gait-free checkpoints accept velocity commands only. Add `--terrain platforms --platform-height 0.16` for platform replay; default training remains flat.

## Gamepad control

Connect the gamepad to the **host** over Bluetooth or USB. The GameSir T4N Lite has been used through its Xbox-compatible interface. This input path does not require ROS 2.

```bash
python3 go2_gym/utils/gamepad.py --list

sudo --preserve-env=DISPLAY,XAUTHORITY bash docker/play.sh \
  --checkpoint outputs/go2_ppo_pd/<run>/model_20000.pt \
  --gamepad --heading-hold --seconds 0 \
  --gamepad-max-vx 1.0 --gamepad-max-vy 0.6 --gamepad-max-yaw-rate 1.0
```

With multiple devices, add `--gamepad-device /dev/input/eventX` using the listed path.

| Control (Xbox labels) | Action |
|---|---|
| Left stick up/down | Forward/backward velocity |
| Left stick left/right | Lateral velocity |
| Right stick left/right | Turn rate |
| D-pad up / right / down / left | `trot` / `pace` / `bound` / `pronk` labels |
| X | Select the behavior parameter shown in the HUD |
| LB / RB | Decrease / increase the selected parameter |
| A / B | Decrease / increase gait frequency |
| Y | Reset while preserving selected behavior commands |

Controls depend on the saved training mode/ranges; gait-free mode has no behavior controls. Button mappings can be overridden with `--gamepad-*-button`. Gamepad replay disables automatic reset and episode timeout and runs until the viewer closes.

**Optional heading hold:** `--heading-hold` passes deliberate turn commands through and holds the heading captured when the turn stick returns to zero. It uses Kp = 1.5, Kd = 0.2, a 0.1 s rate filter, and a correction cap of ±0.5 rad/s further bounded by the selected command range. The HUD separates the user command from `POLICY WZ`. Manual reset/falls clear the controller state. Remove the flag to disable it. Heading hold does not maintain horizontal position.

**Legacy gait labels:** the saved phase convention uses `pace` for front/hind pairs (physical bound) and `bound` for left/right pairs (physical pace). Labels remain unchanged for checkpoint compatibility; evaluation exports `contact_pattern` to identify the physical pattern.

## Evaluation

```bash
sudo bash docker/play.sh \
  --checkpoint outputs/go2_ppo_pd/<run>/model_20000.pt \
  --evaluate --headless --seconds 15 --eval-profile core \
  --eval-repeats 3 --eval-random 8
```

- `core`: shared velocity probes within vx/wz ±1 and vy ±0.3, plus mixed commands.
- `full`: saved-range velocity and behavior probes, including behavior boundaries.
- Each case has repeated initial states; evaluation defaults to nominal materials with noise and dynamics randomization disabled.
- Parallel evaluation does **not** enable the interactive heading controller.

Results go to `outputs/eval_<checkpoint>_<timestamp>/`: `summary.csv`, `tracking.csv`, `manifest.json`, and behavior responses when applicable. Check completion/failure counts alongside tracking errors. Ground boundary exits are separate from robot failures. Steady metrics exclude the first 2 seconds; full-horizon reward scores include startup and assign zero after failure. A configured curriculum boundary may be outside a policy's mastered range.

For CSE diagnosis, pair `--eval-materials randomized` with `--cse-input estimated` and `--cse-input oracle`. The latter feeds true friction/restitution to the fixed actor as a diagnostic; both modes record estimation errors. Posture/contact-schedule metrics are undefined for gait-free policies. Existing local comparison archives are kept in `evaluation_results/` and excluded from Git.

## TensorBoard

Run in a **host** Python environment containing PyTorch, TensorBoard, and NumPy:

```bash
bash scripts/tensorboard.sh
```

Open **http://localhost:6006/#custom_scalars**. The exporter follows the latest `outputs/go2_ppo_pd/` run, synchronizes CSV metrics, and adds checkpoint-based curriculum and learning-rate scalars. Supported charts include episode return/length, mean step reward, value/policy/estimator losses, action standard deviation, and curriculum areas. KL is not recorded by the current exporter.

Set `WTW_TENSORBOARD_PYTHON=/path/to/python` to select the host interpreter. Existing reference curves are optional; set `WTW_TENSORBOARD_REFERENCE_DIR` to their source event directory. `WTW_TENSORBOARD_COMPAT` optionally adds an existing compatibility directory to `PYTHONPATH`. Local events/caches are stored in `.tensorboard/` and excluded from Git. Historical CSVs without timestamps use approximate wall times interpolated from checkpoint times; compare historical runs by **Step**.

## Repository layout

```text
go2_gym/                 Robot environment, rewards, curriculum, wrappers, utilities
go2_gym_learn/           PPO/CSE networks, algorithm, runner, checkpoint state
scripts/                 Training, replay, model preparation, TensorBoard
  diagnostics/           Simulator/model checks and the guided PPO example
docker/                  Container builds, dependencies, host launch scripts
resources/               Robot models, meshes, actuator network, asset licenses
references/              Source manifests and locally obtained reference checkout
docs/reproduction.md     Historical implementation notes and experiment records
assets/                  Project images and simulation media
licenses/                Third-party notices
tests/                   Model mapping regression tests
typings/                 Editor stubs for native simulation dependencies
outputs/                 Local models, checkpoints, logs, and evaluations (ignored)
evaluation_results/      Local archived comparison summaries (ignored)
.tensorboard/            Local TensorBoard data and cache (ignored)
```

Optional checks use existing launchers: `docker/check_go2_joints.sh`, `docker/check_go2_env.sh`, `docker/check_go2_standing.sh`, and `docker/study_ppo.sh`; their logs are kept under `outputs/diagnostics/`. MuJoCo model inspection is available as `python -m scripts.diagnostics.inspect_mujoco_model`. Model/mesh resources, downloaded SDK files, and trained checkpoints are retained locally; trained policies and proprietary SDK packages are not published by Git.

## Acknowledgements and citation

Thanks to [WTW](https://github.com/Improbable-AI/walk-these-ways), [WTW-Go2](https://github.com/Teddy-Liao/walk-these-ways-go2), [RSL-RL](https://github.com/leggedrobotics/rsl_rl), and [Unitree](https://github.com/unitreerobotics). Pinned references are recorded in [source manifests](references/wtw_sources.json), and robot asset provenance in [SOURCE.json](resources/robots/go2/SOURCE.json).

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

Project code is released under [MIT](LICENSE). Third-party code and assets retain their own licenses: [notices](licenses/NOTICE), [RSL-RL](licenses/rsl_rl), [legged_gym](licenses/legged_gym), [actuator network](resources/actuator_nets/LICENSE), and Go2 [models](resources/robots/go2/LICENSE) / [URDF and meshes](resources/robots/go2/LICENSE.unitree_ros). Isaac Gym is supplied separately under NVIDIA's license.
