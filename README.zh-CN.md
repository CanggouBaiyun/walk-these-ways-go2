<div align="center">

# Walk These Ways on Go2

**基于 PPO、并行状态估计与 Isaac Gym 的行为条件四足运动控制。**

[![English](https://img.shields.io/badge/English-switch_language-64748b)](README.md)
[![简体中文](https://img.shields.io/badge/简体中文-当前语言-2563eb)](README.zh-CN.md)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![Simulator](https://img.shields.io/badge/Simulator-Isaac_Gym_Preview_4-76b900)](#安装)
[![Robot](https://img.shields.io/badge/Robot-Unitree_Go2-334155)](resources/robots/go2/SOURCE.json)

[安装](#安装) · [训练](#训练) · [回放](#仿真回放) · [手柄控制](#手柄控制) · [评测](#评测) · [TensorBoard](#tensorboard)

</div>

面向 **Unitree Go2** 的独立 [Walk These Ways](https://github.com/Improbable-AI/walk-these-ways) 实现，参考原作及 [Teddy-Liao 的 Go2 版本](https://github.com/Teddy-Liao/walk-these-ways-go2)。仓库包含并行机器人环境、PPO/CSE 训练、无步态消融、交互回放和并行定量评测。

<!-- 仿真图片/GIF 放在 docs/assets/，例如：
![Go2 在 Isaac Gym 中运动](docs/assets/simulation.gif)
视频建议使用 GitHub 附件链接，避免提交大型录制文件。
-->

## 功能

- **GPU 仿真**：Isaac Gym Preview 4、GPU PhysX、GPU Pipeline 和并行环境。
- **行为条件控制**：速度、四种步态相位模式、步频、抬脚高度、站距、站长、机身高度和俯仰。
- **PPO + CSE**：使用 30 帧观测历史估计摩擦、恢复系数；Actor 输入历史和估计值，Critic 输入历史和特权参数真值。
- **命令课程与域随机化**：命令重采样、接触材料、机身质量、电机强度/偏置、重力、观测噪声和初始状态随机化。
- **两种关节控制**：默认显式 PD，也可选择参考执行器网络。
- **交互回放**：手柄、实时 HUD、可选航向 PD 闭环、固定高度水平跟随镜头、鼠标旋转与缩放。
- **实验工具**：保存和恢复训练状态、实时 TensorBoard、覆盖命令及初始状态的并行评测。

### 默认训练配置

| 配置 | 默认值 |
|---|---|
| 并行环境 | 4096 |
| 关节 PD | Kp = 25，Kd = 0.6 |
| 物理步长 / 策略间隔 | 0.005 s / 0.020 s |
| 动作延迟 | 6 个物理步 |
| 单帧观测 / 历史 | 70 维 / 30 帧 |
| PPO rollout | 每环境 24 个策略步 |
| Actor / Critic 隐藏层 | 512、256、128；ELU |
| 估计器隐藏层 | 256、128；ELU |
| 平地块尺寸 | 5 × 5 m |
| 前向 / 偏航角速度课程上限 | ±2.5 m/s / ±2 rad/s |

课程边界表示配置的训练范围，不代表模型已经掌握全部工况。每次实验保存完整配置，回放与续训读取对应快照。

## 安装

### 运行要求

- Linux x86-64、NVIDIA 显卡/驱动、Docker 和 NVIDIA Container Toolkit。
- 按 NVIDIA 许可单独获取的 **Isaac Gym Preview 4**。
- 可用的 X11/XWayland 图形会话；手柄可选，需支持 Linux evdev。

提供的 Docker 构建针对 **RTX 5070 Ti / SM120**：Ubuntu 22.04 容器、Python 3.8、CUDA 12.8，以及源码构建的 **PyTorch 2.3.1+cu128sm120**。宿主机 Conda 环境与容器运行环境相互独立。

### 获取源码与固定版本 RSL-RL

```bash
git clone --branch baseline https://github.com/CanggouBaiyun/walk-these-ways-go2.git
cd walk-these-ways-go2

git clone https://github.com/leggedrobotics/rsl_rl.git resources/local/references/rsl_rl
git -C resources/local/references/rsl_rl checkout --detach 2ad79cf0caa85b91721abfe358105f869a784121
```

`baseline` 是历史分支名：**当前默认训练运行完整行为条件 WTW**，无步态消融需要显式添加 `--gait-free`。入口直接导入固定的 **RSL-RL v1.0.2** 源码。

### Isaac Gym 与 Docker

解压官方包，确保以下文件存在：

```text
resources/local/downloads/IsaacGym_Preview_4_Package/isaacgym/python/setup.py
```

在宿主机终端执行：

```bash
sudo bash docker/check_gpu.sh
sudo bash docker/build_toolchain.sh
sudo bash docker/build_pytorch.sh
sudo bash docker/build_isaacgym.sh
```

PyTorch 步骤需要源码编译。构建后复用 `wtw-go2:isaacgym-p4-cu128-py38` 镜像，不要将其中的自编译 PyTorch 替换为普通 wheel。其他 Isaac Gym 解压路径通过 `WTW_ISAACGYM_DIR` 指定。安装包从 [NVIDIA](https://developer.nvidia.com/isaac-gym) 获取，不随仓库分发。

VS Code 可使用 **Dev Containers: Reopen in Container**，解释器选择 `/opt/conda/bin/python`。宿主机编辑环境可另装 PyTorch、NumPy、SciPy 和 Pillow，不影响 Docker 运行环境。可选的 MuJoCo 模型检查需要 `pip install -e '.[model-check]'`。

## 训练

### 行为条件 WTW

```bash
sudo bash docker/train.sh --num-envs 4096 --iterations 20000
```

PD 实验保存到 `outputs/go2_ppo_pd/<run>/`。使用执行器网络从头训练：

```bash
sudo bash docker/train.sh --control-type actuator_net --num-envs 4096 --iterations 20000
```

执行器网络实验保存到 `outputs/go2_ppo/<run>/`。

### 无步态消融

```bash
sudo bash docker/train.sh --gait-free --num-envs 4096 --iterations 20000
```

结果保存到 `outputs/go2_gait_free/<run>/`。该模式去掉论文表 1 的六项增强辅助奖励，并屏蔽行为命令与时钟观测，保留速度任务奖励和固定辅助奖励。这是当前实现的 Go2 消融版本；用零填充观测槽位是本项目的实现选择。WTW 与无步态权重不能混用续训。

### 检查点与续训

| 文件 | 内容 |
|---|---|
| `config.json` | 环境、网络、PPO 与启动参数快照 |
| `metrics.csv` | 训练指标；新运行同时记录真实时间戳 |
| `model_<iteration>.pt` | 网络、优化器、轮次、课程、随机状态、可访问的环境和历史状态 |

```bash
sudo bash docker/train.sh \
  --resume outputs/go2_ppo_pd/<run>/model_20000.pt \
  --iterations 5000
```

这里的 `--iterations 5000` 表示在恢复轮次上**再训练 5000 轮**。续训保留原配置，将保留的历史指标复制到新运行并接着记录。新格式检查点恢复环境、历史和随机状态；旧检查点缺少部分状态。PhysX 内部求解器及接触缓存不能序列化，因此不保证 GPU 续训逐位一致。Ctrl+C 会请求在当前 PPO 更新完成后保存。

若希望使用已有配置**重新从头训练**，使用 `--config-from outputs/go2_ppo_pd/<run>/config.json`；控制器和课程范围覆盖用于新实验。环境设置见 [go2_config.py](go2_gym/envs/go2/go2_config.py)，网络及 PPO 参数见 [config.py](go2_gym_learn/ppo_cse/config.py)。

## 仿真回放

```bash
sudo --preserve-env=DISPLAY,XAUTHORITY bash docker/play.sh \
  --checkpoint outputs/go2_ppo_pd/<run>/model_20000.pt \
  --vx 1.0 --vy 0.0 --yaw-rate 0.0 --seconds 30
```

将 `<run>` 替换为实验目录。`DISPLAY`、`XAUTHORITY` 需要对应可用的宿主机 X11 会话。HUD 显示目标/实际运动、姿态和由足端接触测量的实际步频。鼠标右键拖动旋转，滚轮缩放；镜头只做水平跟随，不随机身上下起伏。`--no-hud` 关闭叠加信息。

WTW 模型支持在训练范围内指定 `--gait`、`--frequency`、`--stance-width`、`--stance-length`、`--footswing-height`、`--body-height-offset` 和 `--body-pitch`。无步态模型仅接受速度命令。增加 `--terrain platforms --platform-height 0.16` 可查看平台地形，默认训练仍使用平地。

## 手柄控制

手柄通过蓝牙或 USB 连接到**宿主机**。GameSir T4N Lite 已通过 Xbox 兼容接口使用；这条仿真输入链路不需要 ROS 2。

```bash
python3 go2_gym/utils/gamepad.py --list

sudo --preserve-env=DISPLAY,XAUTHORITY bash docker/play.sh \
  --checkpoint outputs/go2_ppo_pd/<run>/model_20000.pt \
  --gamepad --heading-hold --seconds 0 \
  --gamepad-max-vx 1.0 --gamepad-max-vy 0.6 --gamepad-max-yaw-rate 1.0
```

有多个设备时，添加 `--gamepad-device /dev/input/eventX`，路径使用列表中的实际值。

| 操作（Xbox 键名） | 功能 |
|---|---|
| 左摇杆上下 | 前进 / 后退速度 |
| 左摇杆左右 | 横向速度 |
| 右摇杆左右 | 转向角速度 |
| 十字键上 / 右 / 下 / 左 | `trot` / `pace` / `bound` / `pronk` 标签 |
| X | 切换 HUD 中选中的行为参数 |
| LB / RB | 减小 / 增大选中的行为参数 |
| A / B | 减小 / 增大步频 |
| Y | 重置机器人，保留所选行为命令 |

实际可调项目取决于权重保存的模式和训练范围；无步态模式不提供行为调节。按键可通过 `--gamepad-*-button` 覆盖。手柄回放关闭自动重置和回合超时，持续运行直到关闭窗口。

**可选航向保持：** `--heading-hold` 在主动转向时透传摇杆命令，转向摇杆归零后保持松杆时的航向。参数为 Kp=1.5、Kd=0.2，角速度滤波时间常数 0.1 s，修正上限 ±0.5 rad/s，并受所选命令范围约束。HUD 将手柄命令与 `POLICY WZ` 分开显示；手动重置或摔倒后清空闭环状态。去掉该参数即可关闭。航向保持不提供水平位置保持。

**历史步态命名：** 保存的相位约定中，`pace` 对应前后腿成组（物理 bound），`bound` 对应左右腿成组（物理 pace）。为兼容已有检查点保留标签；评测的 `contact_pattern` 表明实际接触模式。

## 评测

```bash
sudo bash docker/play.sh \
  --checkpoint outputs/go2_ppo_pd/<run>/model_20000.pt \
  --evaluate --headless --seconds 15 --eval-profile core \
  --eval-repeats 3 --eval-random 8
```

- `core`：前向/偏航 ±1、横向 ±0.3 范围内的共同速度探针及混合命令。
- `full`：按保存的训练范围测试速度和行为参数，包括行为边界。
- 每个命令使用多组初始状态，默认使用标称材料，关闭观测噪声及动力学随机化。
- 并行评测**不启用**手柄回放的航向闭环。

结果写入 `outputs/eval_<checkpoint>_<timestamp>/`，包括 `summary.csv`、`tracking.csv`、`manifest.json` 和适用时的行为响应表。跟踪误差应结合完成率与失败数查看；越过地形边界与摔倒分开记录。稳态指标去掉前 2 秒，完整时域奖励包含启动过程并在摔倒后补零。课程配置边界可能超出策略已掌握的范围。

CSE 诊断可使用 `--eval-materials randomized`，分别运行 `--cse-input estimated` 与 `--cse-input oracle`。后者将真实摩擦、恢复系数送入固定 Actor，仅用于诊断；两者均记录估计误差。无步态模型的姿态命令/接触计划指标为未定义值。已有本地对比汇总归档保存在 `resources/local/evaluation_results/`，不提交 Git。

## TensorBoard

在安装有 PyTorch、TensorBoard、NumPy 的**宿主机** Python 环境中运行：

```bash
bash scripts/tensorboard.sh
```

打开 **http://localhost:6006/#custom_scalars**。导出器跟随最新的 `outputs/go2_ppo_pd/` 运行，实时同步 CSV，并从检查点提取课程和学习率。图表包括回合回报/长度、单步奖励、价值/策略/估计损失、动作标准差和课程面积；当前没有记录 KL。

使用 `WTW_TENSORBOARD_PYTHON=/path/to/python` 指定宿主机解释器。参考实验曲线是可选的，可通过 `WTW_TENSORBOARD_REFERENCE_DIR` 指定来源事件目录；`WTW_TENSORBOARD_COMPAT` 可将已有兼容目录加入 `PYTHONPATH`。事件及缓存保存在 `resources/local/tensorboard/`，不提交 Git。没有时间戳的旧 CSV 使用检查点时间插值得到近似墙钟时间，历史实验建议按 **Step** 对比。

## 目录结构

```text
docker/                  镜像构建和宿主机启动脚本
docs/                    历史笔记、媒体、许可和来源清单
  assets/                README 图片与仿真媒体
  licenses/              第三方许可声明
  references/            固定版本来源清单
go2_gym/                 机器人环境、奖励、课程和工具
go2_gym_learn/           PPO/CSE 网络、算法、Runner 和训练状态保存
outputs/                 本地模型、检查点、日志和评测（Git 忽略）
resources/               机器人模型、网格和执行器网络
  local/                 本地 SDK、参考代码、TensorBoard 和归档（Git 忽略）
scripts/                 训练、回放、模型准备和 TensorBoard
  diagnostics/           仿真/模型检查和 PPO 学习示例
  development/           模型映射测试和编辑器类型存根
```

可选检查沿用 `docker/check_go2_joints.sh`、`docker/check_go2_env.sh`、`docker/check_go2_standing.sh` 和 `docker/study_ppo.sh`，日志集中写入 `outputs/diagnostics/`；MuJoCo 模型检查入口为 `python -m scripts.diagnostics.inspect_mujoco_model`。机器人模型/网格、已下载 SDK 和训练检查点均保留在本地，训练权重与专有 SDK 不随 Git 上传。

## 致谢与引用

感谢 [WTW](https://github.com/Improbable-AI/walk-these-ways)、[WTW-Go2](https://github.com/Teddy-Liao/walk-these-ways-go2)、[RSL-RL](https://github.com/leggedrobotics/rsl_rl) 和 [Unitree](https://github.com/unitreerobotics)。固定参考版本见[来源清单](docs/references/wtw_sources.json)，机器人资源来源见 [SOURCE.json](resources/robots/go2/SOURCE.json)。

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

项目代码采用 [MIT](LICENSE)。第三方代码和资源保留各自许可，见[第三方声明](docs/licenses/NOTICE)、[RSL-RL](docs/licenses/rsl_rl)、[legged_gym](docs/licenses/legged_gym)、[执行器网络](resources/actuator_nets/LICENSE)，以及 Go2 [模型](resources/robots/go2/LICENSE) / [URDF 与网格](resources/robots/go2/LICENSE.unitree_ros) 许可。Isaac Gym 需按 NVIDIA 许可单独获取。
