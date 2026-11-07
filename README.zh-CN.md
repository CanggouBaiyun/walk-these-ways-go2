<div align="center">

# Walk These Ways on Go2

**基于 PPO 与并发状态估计的四足机器人行为条件控制。**

[![English](https://img.shields.io/badge/English-switch_language-64748b)](README.md)
[![简体中文](https://img.shields.io/badge/简体中文-当前语言-2563eb)](README.zh-CN.md)

[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![Simulator](https://img.shields.io/badge/Simulator-Isaac_Gym_Preview_4-76b900)](#安装)
[![Robot](https://img.shields.io/badge/Robot-Unitree_Go2-334155)](resources/robots/go2/SOURCE.json)

[论文](https://proceedings.mlr.press/v205/margolis23a.html) · [安装](#安装) · [训练](#训练) · [手柄控制](#手柄控制) · [评测](#评测)

</div>

面向 **宇树 Unitree Go2** 的 **Walk These Ways** 独立复现，参考原版 [WTW](https://github.com/Improbable-AI/walk-these-ways) 和 [WTW-Go2](https://github.com/Teddy-Liao/walk-these-ways-go2)。通过一个策略跟踪速度命令，并在仿真中实时调节步态、步频、机身姿态、抬脚高度和站距等行为参数。

<!-- 仿真展示：把图片或 GIF 放进 assets/，然后替换本段注释。
示例：![Go2 Isaac Gym 仿真](assets/simulation.gif)
MP4 可通过 GitHub Issue/PR 或 README 编辑器上传，再把 GitHub 生成的
视频地址粘贴到这里，避免把大视频提交进 Git。
-->

## 功能

- **GPU 并行仿真**：Isaac Gym Preview 4 + PhysX。
- **PPO + CSE**：MLP 从 30 帧本体感知历史中估计特权环境参数，Actor 根据历史和估计值输出动作。
- **四类步态命令**：`pronk`、`trot`、`pace`、`bound`，各类别使用按表现更新的命令课程。
- **行为参数调节**：步频、抬脚高度、机身高度与俯仰角、站距和站长。
- **交互回放**：Linux 手柄输入、实时 HUD、水平跟随镜头，以及鼠标旋转与缩放。
- **并行评测**：覆盖不同命令和初始状态，导出跟踪数据及各环境的汇总指标。

步态标签沿用参考工程的类别映射。按当前相位约定，`pace` 对应前后配对，`bound` 对应同侧配对，这两个标签与通常的步态名称相反。

## 安装

### 环境要求

- Linux x86-64 宿主机、NVIDIA 显卡及驱动、Docker、NVIDIA Container Toolkit。
- **Isaac Gym Preview 4**，需接受 NVIDIA 许可后单独下载。
- 可用的 X11 或 XWayland 显示会话，用于仿真窗口和 HUD；手柄可选，需兼容 Linux evdev。

仓库提供面向 RTX 5070 Ti / SM120 的 Docker 构建：Ubuntu 22.04 容器、Python 3.8、CUDA 12.8，以及经过补丁处理并从源码编译的 PyTorch 2.3.1。宿主机可以使用 Ubuntu 24.04。

### 1. 获取项目与固定版本的 RSL-RL

```bash
git clone https://github.com/CanggouBaiyun/walk-these-ways-go2.git
cd walk-these-ways-go2

git clone https://github.com/leggedrobotics/rsl_rl.git references/rsl_rl
git -C references/rsl_rl checkout --detach 2ad79cf0caa85b91721abfe358105f869a784121
```

训练入口直接加载这份固定的 **RSL-RL v1.0.2** 源码，不能用其他已安装版本代替。

### 2. 准备 Isaac Gym

解压官方安装包，确保存在以下文件：

```text
downloads/IsaacGym_Preview_4_Package/isaacgym/python/setup.py
```

下载入口：[NVIDIA Isaac Gym](https://developer.nvidia.com/isaac-gym)。仓库不包含此安装包。

### 3. 构建 Docker 环境

```bash
sudo bash docker/check_gpu.sh
sudo bash docker/build_toolchain.sh
sudo bash docker/build_pytorch.sh
sudo bash docker/build_isaacgym.sh
```

PyTorch 从源码编译，耗时较长。镜像构建完成后，训练和回放直接复用镜像。若 Isaac Gym 解压在其他位置，可向最后一个构建脚本传入 `WTW_ISAACGYM_DIR=/absolute/path/to/isaacgym`。

### 编辑器导入配置

仿真依赖安装在 Docker 内。在 VS Code 中安装 **Dev Containers** 扩展，构建镜像后执行 **Dev Containers: Reopen in Container**，前提是运行 VS Code 的用户能够访问 Docker。项目配置会选择 `/opt/conda/bin/python`，`pyrightconfig.json` 则提供固定版本 RSL-RL 和 Isaac Gym 的源码路径。

若在宿主机编辑，可选择已安装 PyTorch、NumPy、SciPy 和 Pillow 的 Python 解释器；可选的 MuJoCo 模型检查还需要 `mujoco`（`pip install -e '.[model-check]'`）。宿主机导入配置只服务于编辑器分析，训练仍使用 Docker 镜像。下方 Docker 启动命令均在**宿主机终端**运行。

## 训练

以下命令均在项目根目录执行：

```bash
sudo bash docker/train.sh --num-envs 4096 --iterations 3000
```

训练输出位于 `outputs/go2_ppo/<run>/`：

| 文件 | 内容 |
|---|---|
| `config.json` | 环境、网络和训练配置 |
| `metrics.csv` | 训练指标 |
| `model_<iteration>.pt` | 模型、优化器及课程状态 |

使用保存的配置，**再训练** 3000 次迭代：

```bash
sudo bash docker/train.sh \
  --resume outputs/go2_ppo/<run>/model_3000.pt \
  --iterations 3000
```

环境配置见 [go2_config.py](go2_gym/envs/go2/go2_config.py)，网络与 PPO 配置见 [config.py](go2_gym_learn/ppo_cse/config.py)。权重需要符合当前 `wtw-go2-native-v1` 观测与动作约定。仓库不包含本地训练生成的策略权重。

## 仿真回放

将 `<run>` 替换为实际训练目录：

```bash
sudo --preserve-env=DISPLAY,XAUTHORITY bash docker/play.sh \
  --checkpoint outputs/go2_ppo/<run>/model_3000.pt \
  --gait trot --vx 0.6 --vy 0.0 --yaw-rate 0.0 --seconds 30
```

`DISPLAY` 与 `XAUTHORITY` 必须对应可用的宿主机 X11 会话。镜头只跟随水平位置，不随机器人身体上下起伏；**鼠标右键拖动**旋转视角，**滚轮**缩放。添加 `--no-hud` 可隐藏信息面板。

其他行为参数可通过以下选项覆盖：

```text
--frequency 3.0          --footswing-height 0.08
--body-height-offset 0  --body-pitch 0
--stance-width 0.25     --stance-length 0.40
```

机身高度命令是相对保存配置中参考高度的偏移量，俯仰角单位为弧度。命令应处于该权重训练时的范围内；课程配置的最大范围不等于策略已经掌握的范围。

## 手柄控制

先通过蓝牙或 USB 将手柄连接到**宿主机**。GameSir T4N Lite 已通过 Xbox 兼容蓝牙接口使用；此仿真输入链路不需要 ROS 2。

```bash
python3 go2_gym/utils/gamepad.py --list

sudo --preserve-env=DISPLAY,XAUTHORITY bash docker/play.sh \
  --checkpoint outputs/go2_ppo/<run>/model_3000.pt \
  --gamepad --gait trot \
  --gamepad-max-vx 1.0 --gamepad-max-vy 0.6 --gamepad-max-yaw-rate 1.0
```

若连接了多个手柄，添加 `--gamepad-device /dev/input/eventX`，路径使用 `--list` 的输出。

| 操作 | 功能 |
|---|---|
| 左摇杆上下 | 前进 / 后退速度 |
| 左摇杆左右 | 横向速度 |
| 右摇杆左右 | 转向角速度 |
| 十字键 ↑ / → / ↓ / ← | `trot` / `pace` / `bound` / `pronk` |
| X | 循环选择站距 → 步频 → 抬脚高度 → 机身高度 → 俯仰角 → 站长 |
| LB / RB | 减小 / 增大当前选中的参数 |
| A / B | 步频减小 / 增大 0.1 Hz |
| Y | 重置机器人，保留行为命令 |

HUD 显示命令、实际运动状态、当前步态及所选参数。手柄模式默认持续运行，直到关闭窗口；关闭自动重置和回合超时。表中采用 Xbox 按键名称，可通过 `--gamepad-*-button` 选项覆盖映射。可调参数取决于该权重保存的训练配置。

## 评测

对所有已训练步态类别进行单参数、混合命令和多初始状态评测：

```bash
sudo bash docker/play.sh \
  --checkpoint outputs/go2_ppo/<run>/model_3000.pt \
  --evaluate --headless --seconds 15 \
  --eval-repeats 3 --eval-random 8
```

结果保存到 `outputs/eval_<checkpoint>_<timestamp>/`，包含 `summary.csv`、`tracking.csv` 和 `manifest.json`。指标涵盖速度跟踪误差、航向与横向偏移、存活情况和行为参数表现。评测会覆盖配置范围，包括课程尚未开放的命令；请通过 `manifest.json` 确认评测是否完整结束。

## 目录结构

```text
go2_gym/          仿真环境、奖励、课程、封装与工具
go2_gym_learn/    PPO/CSE 网络、训练算法和 Runner
go2_gym_deploy/   为实机部署预留的包
scripts/         训练、回放、模型准备和检查入口
docker/          容器构建与启动脚本
resources/       Go2 模型、网格和执行器模型
assets/          README 图片与仿真展示素材
licenses/        第三方代码许可声明
```

详细实现说明与源码对照集中放在 [REPRODUCTION.md](REPRODUCTION.md)。

## 致谢与引用

本项目参考了 [Walk These Ways](https://github.com/Improbable-AI/walk-these-ways)、[WTW-Go2](https://github.com/Teddy-Liao/walk-these-ways-go2)、[RSL-RL](https://github.com/leggedrobotics/rsl_rl) 和 [Unitree](https://github.com/unitreerobotics) 的方法与开源资源。机器人资源来源见 [SOURCE.json](resources/robots/go2/SOURCE.json)。

引用原始方法时，请引用：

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

## 许可证

项目代码采用 [MIT License](LICENSE)。第三方代码和资源保留各自许可，见[第三方声明](licenses/NOTICE)、[RSL-RL 许可](licenses/rsl_rl)、[legged_gym 许可](licenses/legged_gym)、[执行器模型许可](resources/actuator_nets/LICENSE)及 Go2 [模型](resources/robots/go2/LICENSE) / [URDF 与网格](resources/robots/go2/LICENSE.unitree_ros)许可。Isaac Gym 需按 NVIDIA 的许可单独获取。
