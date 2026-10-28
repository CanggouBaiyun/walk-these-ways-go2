# Walk These Ways on Go2：复现计划与工作记录

使用 RTX 5070 Ti 和已开放低层控制的 Go2 Air，逐步实现 Walk These Ways（WTW）的训练、评估与部署。自己实现机器人环境、观测与动作接口、奖励、行为条件、策略扩展和 SDK2 部署；PPO 初期采用固定版本的 RSL-RL，原仓库用于核对方法与接口。

本文件集中维护详细计划、进度、学习安排、本地环境记录和参考资料；根目录 `README.md` 保留简洁的项目介绍和文档入口。项目自身维护这两份 Markdown。目录职责沿用 Go2 参考项目，训练配置放在对应的 Python 配置模块，实验配置快照写 YAML，结果写 CSV/JSON，构建方法写 Dockerfile 和脚本。

## 当前进度

- [x] 建立独立项目目录 `/home/bot/Project/wtw_go2`。
- [x] 模型检查脚本确认 12 个 SDK2 关节与 12 个 MuJoCo 执行器一一对应。
- [x] 建立 `go2_gym`、`go2_gym_learn`、`go2_gym_deploy` 包入口及 `scripts/test.py`，与 Go2 参考仓库的模块职责对齐。
- [x] 将 Go2 MJCF 和所需网格放入 `resources/robots/go2/`，保留来源版本、校验值与许可证；模型检查不再依赖其他项目的绝对路径。
- [x] 下载并核对两份 RTX 50 系 Isaac Gym 教程 PDF，原文保留在本地 `references/`。
- [x] 初始化本地 Git，默认分支为 `main`；已通过 SSH 绑定远程仓库，首次提交已推送至 `origin/main`。
- [x] M0：本地 Git、GitHub 空仓库、首次提交和推送。
- [x] M2 前半段：5070 Ti 容器内的原生 CUDA、PyTorch 运算和 SM120 CUDA 扩展检查。
- [ ] M1：PPO / RSL-RL 基础与复现规格。
- [x] M2：5070 Ti 上的基础 GPU 仿真环境验收（PyTorch、gymtorch、GPU PhysX、GPU pipeline）。
- [ ] M3：单机器人仿真与 PD 动作接口。
- [ ] M4：并行环境、重置与观测接口。
- [ ] M5：单一小跑 PPO 基线。
- [ ] M6：WTW 多步态条件与行为调节。
- [ ] M7：历史输入、估计分支、课程学习与域随机化。
- [ ] M8：定量评估与第二仿真器验证。
- [ ] M9：Go2 SDK2 接入与分级实机验证。

当前工作切回 M1。M2 已验收，但 M1 的 PPO / RSL-RL 源码学习尚未完成；M3 关节检查脚本虽已准备，暂缓执行，待完成 M1 的基础阅读后继续。后续每项学习是否完成，以使用者能解释对应的数据流和张量含义为准。

2026-10-27：`python -m scripts.test` 通过；3 项回归检查覆盖原模型映射、打乱执行器顺序和重复绑定关节。当前尚未实现 PD 站立、训练或实机控制。隔离执行环境没有暴露 GPU 设备；已在宿主机通过 `nvidia-smi` 确认 5070 Ti 和驱动正常，M2 的 GPU 检查应在宿主机执行。

投入时间按每天 7–8 小时、每周 7 天安排，基础复现以 4 周为推进目标、预留至 6 周；完整对照实验和复杂动作按 2–3 个月准备。第 1 周先验证 Docker/GPU/Isaac Gym 环境，同时完成 PPO/RSL-RL 基础和单机器人接口。

## M0：先建立自己的 GitHub 仓库

远程仓库为 [CanggouBaiyun/walk-these-ways-go2](https://github.com/CanggouBaiyun/walk-these-ways-go2)，本地目录为 `/home/bot/Project/wtw_go2`，分支为 `main`。已将 `origin` 绑定到 `git@github.com:CanggouBaiyun/walk-these-ways-go2.git`；2026-10-27 完成首次提交 `438a1ec` 和推送，`main` 已跟踪 `origin/main`。

建议开发初期保持私有，在基础训练可复现、安装说明和模型来源整理清楚，并确定项目许可证后，再由仓库所有者决定公开时间。可见性设置由所有者在 GitHub 管理，本次配置不修改仓库可见性；后续操作参考 [GitHub 可见性说明](https://docs.github.com/en/repositories/managing-your-repositorys-settings-and-features/managing-repository-settings/setting-repository-visibility)。

下面保留首次建仓与接入步骤，供在其他电脑重现操作时参考：

1. 本地使用 `main` 分支。若尚未初始化，在项目目录运行 `git init -b main`。
2. 本项目远程仓库已创建。首次新建空仓库时不要勾选自动创建 README、`.gitignore` 或 LICENSE，以便直接推送本地文件。
3. 检查提交者身份与待提交文件，完成首次提交。下面命令在项目目录执行；身份已有配置时无需重复设置。

```bash
cd /home/bot/Project/wtw_go2
git config --get user.name
git config --get user.email
```

如果为空，填写自己的身份；邮箱也可使用 GitHub 的 noreply 邮箱：

```bash
git config user.name '你的名字'
git config user.email '你的GitHub邮箱或noreply邮箱'
git status --short
git add README.md REPRODUCTION.md .gitignore .gitattributes setup.py go2_gym go2_gym_learn go2_gym_deploy scripts resources tests
git diff --cached --stat
git commit -m "chore: initialize independent WTW Go2 reproduction"
```

4. 本机使用已验证的 SSH 身份认证推送；只有尚未绑定远程仓库时才执行 `remote add`。

```bash
git remote add origin git@github.com:CanggouBaiyun/walk-these-ways-go2.git
git remote -v
git push -u origin main
```

以上命令只用于首次接入；已经存在 `origin` 时先核对地址。**验收：GitHub 上能看到 README、复现记录、包目录、资源和模型检查入口，分支为 `main`。** 顺序参考 [GitHub 官方说明](https://docs.github.com/en/migrations/importing-source-code/using-the-command-line-to-import-source-code/adding-locally-hosted-code-to-github)。

后续每完成一个能运行的小步骤就提交一次，例如 `feat: add Go2 PD action interface`。`main` 保持可运行，较大的实验可用独立分支；阶段验收通过后可打 `m05-trot-baseline` 一类标签。GitHub Issues 可按 M1–M9 建任务，进度仍以本页勾选项为入口。

`.gitignore` 排除训练权重、日志、视频、虚拟环境、安装包和本地 PDF。源码、配置和构建脚本入库；当前已包含 Go2 MJCF、16 个网格和 Unitree BSD 许可证，文件来源与哈希记录在 `resources/robots/go2/SOURCE.json`。这些资源只用于初期 MuJoCo 模型检查，Isaac Gym 所需的模型导入将在 M2–M3 核对。

## M1：学到能排查训练，并整理复现规格

2026-10-27：使用者指出尚未进行 RSL-RL 阅读，因此先完成本节，再推进 M3。阅读版本固定为官方 `v1.0.2`（作为初期 PPO 学习和接入基线，Go2 训练接入尚未验收），依次阅读：

1. [`OnPolicyRunner.learn`](https://github.com/leggedrobotics/rsl_rl/blob/v1.0.2/rsl_rl/runners/on_policy_runner.py)：识别采样循环和参数更新的边界，区分 step、rollout、iteration、episode。
2. [`ActorCritic`](https://github.com/leggedrobotics/rsl_rl/blob/v1.0.2/rsl_rl/modules/actor_critic.py)：观测、Actor/Critic 输出、高斯分布、采样与确定性推理。
3. [`RolloutStorage`](https://github.com/leggedrobotics/rsl_rl/blob/v1.0.2/rsl_rl/storage/rollout_storage.py)：时间和并行环境两个维度，以及每个张量在更新中的用途。
4. [`PPO.compute_returns` / `PPO.update`](https://github.com/leggedrobotics/rsl_rl/blob/v1.0.2/rsl_rl/algorithms/ppo.py)：从 GAE、概率比和 clip 对应到损失、梯度和优化器。
5. 在明确的最小环境上观察一个采样与更新周期，再整理 Go2 的环境接口规格。

当前学习记录：

- [x] 对照官方源码讲解采样循环、Actor/Critic、高斯动作、联合对数密度、Storage 维度、GAE、优势标准化、Actor/Critic clip、熵正则及终止/截断边界。
- [x] 准备最小 PPO 调用练习，并在本机 CPU 上验证两轮采样和更新。
- [x] 使用者在目标 Python 3.8 / PyTorch 2.3.1 容器中完成一轮 GPU 练习。
- [ ] 结合实际输出解释样本、回报目标和更新，并定位对应源码。
- [ ] 完成下表所列的 Go2 复现规格，M1 整体仍未完成。

### M1 最小运行练习

2026-10-28 已把官方 `v1.0.2` 源码下载至本地 `references/rsl_rl/`，固定提交为 `2ad79cf0caa85b91721abfe358105f869a784121`。源码缓存整体被 Git 忽略，保留库本身的许可证；本项目仅提交 `references/rsl_rl_source.json` 记录来源与文件 SHA256。现在可在本机编辑器直接打开：

- `references/rsl_rl/rsl_rl/runners/on_policy_runner.py`
- `references/rsl_rl/rsl_rl/modules/actor_critic.py`
- `references/rsl_rl/rsl_rl/storage/rollout_storage.py`
- `references/rsl_rl/rsl_rl/algorithms/ppo.py`

在其他机器重现源码缓存时，运行以下命令；已有该目录时直接核对版本，不重复克隆：

```bash
git clone --depth 1 --branch v1.0.2 https://github.com/leggedrobotics/rsl_rl.git references/rsl_rl
git -C references/rsl_rl rev-parse HEAD
```

练习入口为 `scripts/study_ppo.py`，直接导入固定源码中的 `ActorCritic` 和 `PPO`，不向宿主机安装库。练习将 `OnPolicyRunner.learn()` 的核心 API 调用顺序展开，便于在采样、回报计算和更新之间打印数据；当前不调用完整 Runner 的日志/存档逻辑。

环境是脚本内的四个独立速度变量，每份观测为 `[当前速度, 目标速度]`，动作是一维加速度。速度按 `v_next = v + 0.05 * clip(action, -1, 1)` 更新，奖励为 `-(v_next - command)^2 - 0.01 * clipped_action^2`。它是持续任务，`dones` 全为 False；采满一批时使用末状态价值 bootstrap。这个练习用于观察真实 PPO 调用与参数更新；Go2 的关节控制仍属于 M3。

初始配置：4 个环境、每个采样 8 步，共 32 条样本；2 个 mini-batch，每批 16 条，训练 2 个 epoch，每轮执行 4 次 Adam 更新。Actor 和 Critic 都使用两层 16 单元的隐藏层；动作初始标准差为 0.5，学习率 `1e-3`，gamma `0.99`、lambda `0.95`、clip `0.2`，价值损失权重 1、熵权重 0.01。

在宿主机执行：

```bash
sudo bash docker/study_ppo.sh
```

脚本复用已验证的 `wtw-go2:isaacgym-p4-cu128-py38` 镜像，以只读方式挂载项目，用 GPU 执行一轮练习；无需重建镜像。输出包括逐步张量尺寸、第一步观测/动作/奖励、Storage 尺寸、旧价值与回报目标、原始和标准化优势、损失、实际 Adam 步数、Actor 权重变化量及更新后的动作标准差。日志保存在脚本打印的 `/tmp/wtw-m1-ppo.*.log`。也可通过 `sudo bash docker/study_ppo.sh --iterations 2` 观察第二轮的数据和更新。

2026-10-28 已完成 Python 3.8 / Bash 语法检查，并在本机已有的 PyTorch `2.9.1+cu128` 环境中用 CPU 连续执行两轮。两轮均收集 32 条样本、执行 4 次 Adam 更新，Actor 首层权重变化范数约为 `0.011247` / `0.013609`，标准化优势均值约 0、标准差约 1，更新后 Storage 游标归零，最后出现：

```text
PASS: M1 PPO rollout, GAE and parameter update traced
```

以上是脚本的 CPU 预检查。2026-10-28 使用者随后在目标容器中完成一轮 GPU 运行，完整日志为 `/tmp/wtw-m1-ppo.r5xL0i.log`，已核对：PyTorch `2.3.1+cu128sm120`、设备 `cuda:0`，每轮 32 条样本，Storage 观测尺寸 `(8, 4, 2)`、动作和回报尺寸 `(8, 4, 1)`；标准化优势均值约 0、标准差约 1；价值损失 `9.305501`、Actor 损失 `0.004052`；实际执行 4 次 Adam 更新，Actor 首层权重变化范数 `0.009487`，动作标准差从 `0.5` 更新为约 `0.503623`，Storage 游标归零，最后出现上述 PASS。此次目标容器中的 PPO 最小运行验收通过，继续结合日志学习数据流和整理 Go2 接口规格。

日志中第一个时间步、第一个环境的旧价值约为 `0.127850`、回报目标约为 `-6.075166`，二者之差约为 `-6.203016`，与原始 GAE 输出对应。环境奖励采用负平方误差与动作代价，值为负符合定义；初始 Critic 尚未拟合这些回报，正的初始估值并不代表回报为正。本次验收检查调用流程、数值与参数更新，策略性能需另用后续训练和评估观察。不同设备上的随机采样数值可能不同，比较时以张量尺寸、更新次数及参数变化为准。

安排三个学习单元，可与 M2 的环境搭建交替进行；已经掌握的单元可跳过。

| 单元 | 具体内容 | 学习完成的标志 |
| --- | --- | --- |
| PPO 数据流 | 状态、观测、动作、奖励、回合；Actor/Critic；高斯策略；采样与确定性推理；on-policy 采样 | 能说清机器人一次动作如何进入一批训练数据 |
| PPO 更新 | 回报、优势、GAE、旧/新策略概率比、clip、价值损失、熵；真实终止与时间截断的 bootstrap | 能解释优势正负的作用，以及为什么不能把所有 `done` 都当作失败 |
| RSL-RL 阅读 | 沿 Runner → ActorCritic → 环境 step → RolloutStorage → PPO update 跟一次调用；查看批次形状与日志 | 能定位观测维度、策略网络、采样长度、学习率和 checkpoint 配置 |

可用简单控制任务练习调用已有 PPO，确认会记录曲线、加载策略和解释数据流。手写 PPO 是后续可选练习，不作为 Go2 复现的前置门槛。

把论文与参考代码核对成以下规格，等实现时逐项填实；初期简化要标明，最终再对齐论文方法。

| 项目 | 需要确定的内容 | 最终保存位置 |
| --- | --- | --- |
| 机器人 | 关节/足端名称、SDK2 顺序、关节范围、质量惯量、站姿、电机限幅 | `go2_gym/envs/go2/go2_config.py` |
| 观测 | 每项来源、维度、坐标系、归一化、噪声；历史长度及重置 | `go2_gym/envs/base/legged_robot_config.py`，Go2 配置覆盖 |
| 动作 | 12 关节位置偏置、缩放、限幅、PD；物理步长与策略执行间隔 | `go2_gym/envs/go2/go2_config.py` |
| 命令 | 三维速度指令；8 维行为指令；范围、重采样周期 | `go2_gym/envs/go2/go2_config.py` |
| 奖励 | 公式、符号、单位、权重、时间步缩放、总奖励组合方式 | `go2_gym/envs/` 的奖励实现及对应配置 |
| 学习 | 网络、历史与估计分支、PPO 超参数、种子、训练/评估边界 | `go2_gym_learn/` 与 `scripts/train.py` |

**验收：能解释完整训练循环；上述配置不存在含义不明的维度和索引。** 文件按实际实现逐个创建，不先堆空配置。

## M2：验证 5070 Ti 上的仿真训练环境

先尝试与原项目相近的 **Isaac Gym Preview 4 + Docker**。NVIDIA 已停止支持 Isaac Gym；50 系 G1 教程提供了值得验证的路径，不能代替本机验收。

### 宿主机基线与安装入口

2026-10-27 已检查：Ubuntu 24.04.4 amd64，RTX 5070 Ti，驱动 `580.178.04`，显存 `16303 MiB`，内存约 46 GiB，项目磁盘可用约 1.6 TiB。宿主机 GPU 查询成功。使用者在本机终端执行安装脚本后的日志确认：Docker CE `29.9.2`、Containerd `2.4.2`、NVIDIA Container Toolkit `1.20.1` 已安装，Docker 的 `nvidia` runtime 已注册。

- [x] 宿主机 GPU 和驱动可用。
- [x] Docker CE / NVIDIA Container Toolkit 安装及 runtime 配置。
- [x] CUDA 基础容器中执行 GPU 查询。
- [x] Python 3.8 / CUDA 12.8 开发镜像构建与原生 SM120 CUDA 运算。
- [x] Python 3.8 / PyTorch CUDA 张量运算、反向传播、Adam 和 SM120 CUDA 扩展编译运行。
- [x] Isaac Gym GPU PhysX 与 GPU pipeline：1、16、128 个环境连续步进、碰撞和张量重置。

按 [Docker 官方 Ubuntu 安装说明](https://docs.docker.com/engine/install/ubuntu/) 和 [NVIDIA Container Toolkit 安装说明](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html) 准备了两个脚本。在宿主机终端、项目根目录执行：

```bash
sudo bash docker/install_host_tools.sh
sudo bash docker/check_gpu.sh
```

第一个脚本配置官方 apt 源，安装 Docker CE 和 NVIDIA Container Toolkit，并配置 GPU runtime；检测到已有冲突包时会停止，不自动卸载容器服务。第二个脚本用 CUDA 12.8 基础镜像执行 `nvidia-smi`，只验证容器 GPU 透传，不能据此认定 PyTorch 和 GPU PhysX 已通过。

两个脚本已通过 Bash 语法检查。最初的自动安装尝试因宿主机 `sudo` 需要密码而停止，随后由使用者在本机终端完成安装与容器检查。`nvidia/cuda:12.8.0-base-ubuntu22.04` 容器内已输出 `NVIDIA GeForce RTX 5070 Ti, 580.178.04, 16303 MiB`，GPU 透传通过。使用者日志中的镜像 digest 为 `sha256:12242992c121f6cab0ca11bccbaaf757db893b3065d7db74b933e59f321b2cf4`。

### 构建 Python 3.8 / CUDA 开发镜像

下一步在宿主机项目目录执行：

```bash
sudo bash docker/build_toolchain.sh
```

脚本使用 `docker/Dockerfile`，基于 `nvidia/cuda:12.8.0-devel-ubuntu22.04` 构建 `wtw-go2:toolchain-cu128-py38`。`devel` 镜像提供 `nvcc`，上一项透传测试使用的 `base` 镜像不作为编译环境。固定版本的 Miniconda 安装器直接提供 Python 3.8，其版本和 SHA256 来自 [官方归档索引](https://repo.anaconda.com/miniconda/)，构建时校验；Python 构建依赖保存在 `docker/requirements-toolchain.txt`。

镜像构建后，脚本会启动临时 GPU 容器，验证 Python 版本，并用 `nvcc -arch=sm_120` 编译、运行 `docker/cuda_smoke.cu`。使用者的运行输出已确认：Python `3.8.18`、NumPy `1.23.5`、nvcc `12.8.61`、GPU compute capability `12.0`，并出现 `PASS: native CUDA kernel returned 42`。开发镜像和原生 CUDA 测试通过；这一阶段未安装 PyTorch 或 Isaac Gym。

### 编译并验证 PyTorch 2.3.1

源码固定为官方 `v2.3.1` 标签对应提交 `63d5e9221bedd1546b7d364b5ce4171547db12a9`，构建后的版本标识为 `2.3.1+cu128sm120`。在宿主机项目目录运行：

```bash
sudo bash docker/build_pytorch.sh
```

脚本构建 `wtw-go2:torch231-cu128-py38`，下载固定源码与递归子模块，应用 `docker/pytorch-sm120.patch` 后生成 wheel，再执行 GPU 检查。默认使用 4 个编译任务，源码编译可能耗时数小时；需要降低内存占用时可运行 `sudo env WTW_MAX_JOBS=2 bash docker/build_pytorch.sh`。BuildKit 缓存保留本机中间编译产物，便于失败后重试；成功的 wheel 保存在镜像 `/opt/wheels/`。

补丁按实际官方源码处理三处问题：

1. CMake 的 `select_compute_arch.cmake` 数字表达式允许两位主版本号。
2. `torch/utils/cpp_extension.py` 架构白名单加入 `12.0`。
3. 扩展编译参数转换正确生成 `compute_120` / `sm_120`；旧代码按固定字符位置处理 `12.0` 会生成错误参数。

补丁已经对固定提交的源码进行应用检查，且通过实际 CMake 函数和 Python 扩展架构函数检查：SM120 与 PTX 参数正确，8.6/9.0a 的转换仍正常，未知扩展架构仍被拒绝。检查不导入 PyTorch，可在长时间编译前发现补丁错误。源码参考：[CMake 架构解析](https://github.com/pytorch/pytorch/blob/v2.3.1/cmake/Modules_CUDA_fix/upstream/FindCUDA/select_compute_arch.cmake)、[CUDA 扩展编译](https://github.com/pytorch/pytorch/blob/v2.3.1/torch/utils/cpp_extension.py)。

此 wheel 面向单卡 SM120，使用旧 C++ ABI，构建时关闭 cuDNN、分布式、cuSPARSELt 和 Kineto；目标是先验证本项目 MLP/PPO 所需的 CUDA 功能。原生构建使用系统 CUDA，wheel 安装使用 `--no-deps`，构建与运行依赖单独固定在 `docker/requirements-pytorch.txt`，不从 PyPI 安装另一个 torch。源码提交、补丁哈希和 Python 依赖快照保存在镜像 `/opt/wtw/`。

构建后的检查包括元素运算、矩阵乘法、反向传播、Adam 更新，以及现场编译并执行 CUDA 扩展；预期最后出现：

```text
PASS: PyTorch CUDA ops, matrix multiplication, autograd and Adam
PASS: SM120 CUDA extension compiled and ran
```

首次完成源码编译后，`import torch` 报错：Miniconda 的 `/opt/conda/lib/libstdc++.so.6` 缺少 `GLIBCXX_3.4.30`，与编译时的系统 C++ 运行库不匹配。最终运行阶段现将 Conda 中的 `libstdc++.so.6` 和 `libgcc_s.so.1` 链接到容器内系统编译器配套库，先检查所需符号，再在镜像构建中执行 `import torch`。修改只位于最终运行阶段，保持工具链和源码编译阶段不变。这项修复只修改容器，不修改宿主机 Conda；`GLIBCXX` 符号版本与 `_GLIBCXX_USE_CXX11_ABI=0` 是不同的兼容性要求。

2026-10-27 使用者重跑日志确认：耗时的源码编译步骤为 `CACHED`，系统运行库为 `/usr/lib/x86_64-linux-gnu/libstdc++.so.6.0.30`，`import torch` 检查通过。容器内 Python `3.8.18`、PyTorch `2.3.1+cu128sm120`、CUDA `12.8`，设备为 RTX 5070 Ti；上述两行 GPU 检查均出现 `PASS`。扩展编译命令包含 `-gencode=arch=compute_120,code=sm_120` 和 `_GLIBCXX_USE_CXX11_ABI=0`，编译后已实际执行内核。已验证镜像 `wtw-go2:torch231-cu128-py38` 的 manifest list digest 为 `sha256:53f41b84f7666b7ef36f0885956adece2435d5112ab13218c0dda6744aff76dd`。

启动时另有 Bash 加载 Conda `libtinfo.so.6` 的版本信息警告，未阻止这次运行或两项 GPU 测试。当前 PyTorch 阶段通过；扩展测试验证了后续 gymtorch 所需的基础编译能力，Isaac Gym 自身仍需单独安装并测试 GPU PhysX，M2 尚未全部完成。

### 安装并验证 Isaac Gym Preview 4

2026-10-27 使用者已从 [NVIDIA 官方下载页](https://developer.nvidia.com/isaac-gym/download) 获取并解压安装包，位置为 `downloads/IsaacGym_Preview_4_Package/isaacgym/`。本地 `setup.py` 和发布记录标识为 `1.0.preview4`，含 Python 3.8 绑定、PhysX GPU 动态库、gymtorch 源码及官方文档。`downloads/` 已被 Git 忽略；包文件不提交到仓库。

本次本地关键文件 SHA256（用于识别使用的文件，并非 NVIDIA 公布的校验值）：

- `gym_38.so`：`447166f3a11439b39c71284f9ba6c3a40e34e29a9f556f549469a439ff2717a5`。
- `libPhysXGpu_64.so`：`2a475f5710f2ace40ab0f2342c363415ad94726418af7412186d8b7f161c1dce`。

在宿主机项目目录执行：

```bash
sudo bash docker/build_isaacgym.sh
```

脚本使用独立的 `docker/Dockerfile.isaacgym`，从本机已验证的 `wtw-go2:torch231-cu128-py38` 继承，构建 `wtw-go2:isaacgym-p4-cu128-py38`，不重新编译 PyTorch。本地包通过 BuildKit 命名上下文复制进镜像。安装使用 `--no-deps --no-build-isolation` 保留现有 torch，另外固定 SciPy、Pillow、imageio 和 Ninja；当前无图像功能的验证不安装 Isaac Gym 元数据中声明的 torchvision，因此完整 `pip check` 仍会报告该依赖缺失。图像相关扩展示例需后续单独补齐兼容依赖。容器内的 `libtinfo.so.6` 链接到系统版本，以处理上一阶段的 Bash 警告。关键包文件的哈希保存在镜像 `/opt/wtw/isaacgym-source.json`。

随后在一个临时容器中，依次用独立 Python 进程检查 1、16、128 个环境。`docker/check_isaacgym.py` 先加载 Isaac Gym，再加载 torch，触发真实 gymtorch 扩展编译。测试使用无窗口的程序生成方块，图形设备设为 `-1`；明确启用 GPU PhysX 和 GPU pipeline，要求状态及接触张量位于 CUDA，检查 360 步下落、地面碰撞、稳定支撑，再用 CUDA 张量重置并继续 30 步。每组输出状态范围、计时及如下标记：

```text
PASS: Isaac Gym GPU PhysX + GPU pipeline, 1 envs, 390 steps, contacts and reset
PASS: Isaac Gym GPU PhysX + GPU pipeline, 16 envs, 390 steps, contacts and reset
PASS: Isaac Gym GPU PhysX + GPU pipeline, 128 envs, 390 steps, contacts and reset
```

任一组失败即停止，不自动切换 CPU；仿真日志另存至脚本打印的 `/tmp/wtw-isaacgym.*.log`，便于检查原生库错误。计时包含状态刷新及验证开销，仅为本次基础测试的观测值，不能作为 Go2 训练吞吐。安装包位于其他目录时可使用 `sudo env WTW_ISAACGYM_DIR=/完整路径/isaacgym bash docker/build_isaacgym.sh`。

2026-10-27 已读取使用者运行留下的完整日志 `/tmp/wtw-isaacgym.Dqe3pr.log`：三组均出现上述 PASS；原生启动日志明确显示 `Using GPU PhysX`、`Physics Device: cuda:0` 和 `GPU Pipeline: enabled`。三组状态张量均位于 `cuda:0`，方块最终高度为 `0.1000 m`，接触及重置检查通过；gymtorch 首次编译成功，后续进程复用缓存。基础 GPU 仿真环境验收通过，下一步验证 Go2 关节系统；该结果还不代表机器人训练或站立已完成。

1. 检查宿主机 GPU、驱动、Docker 与 NVIDIA Container Toolkit，记录结果。
2. 参考本地教程，验证 CUDA 12.8 容器、Python 3.8 和源码编译 PyTorch 的组合；补丁、版本和编译命令写进构建文件，版本以实际构建结果为准。
3. 固定能配合该 Python/PyTorch 组合工作的 RSL-RL 版本，不直接安装最新版。WTW 自身包含训练扩展，后面还需实现历史与估计分支。
4. 验证真实 CUDA 张量运算，再验证 GPU PhysX、GPU pipeline 和连续多环境步进；保留启动日志和吞吐数据。
5. 从 1、16、128 个环境逐级检查，再按显存与运行结果增加数量。能打开窗口或 `torch.cuda.is_available()` 为真不算完成。

产物：`docker/Dockerfile`、实际需要的补丁、固定依赖清单、最小仿真检查脚本。Isaac Gym 安装包留在本地，按 NVIDIA 许可获取。

**验收：在 5070 Ti 上确认 GPU 物理仿真和张量管线持续运行。** 若日志证实旧 PhysX 不兼容，先定位具体库与错误，再改用 Isaac Lab，并在本页记录迁移差异。M1 和模型检查可继续推进，不必等待大型编译结束。

## M3：建立单机器人模型与控制接口

### 当前步骤：URDF 导入与固定机身关节测试

官方本地 `docs/_sources/programming/assets.rst.txt` 说明 Isaac Gym 的 MJCF 导入器仅支持基本几何体，不支持网格。因此另行保留 [宇树官方 Go2 URDF](https://github.com/unitreerobotics/unitree_ros/blob/7919cba47a3f68888f3b084945b0ffbf3bb3763a/robots/go2_description/urdf/go2_description.urdf)，固定提交 `7919cba47a3f68888f3b084945b0ffbf3bb3763a`，位置为 `resources/robots/go2/urdf/go2_source.urdf`，许可证为同目录上级的 `LICENSE.unitree_ros`，来源及哈希追加在 `SOURCE.json`。该文件 Git blob SHA 与官方一致。

`scripts/prepare_go2_urdf.py` 从原件生成 `go2_primitives.urdf`，仅把网格视觉元素换成碰撞几何的可视化副本，避免初期测试依赖 DAE 网格。已用规范化 XML 核对：去掉视觉元素后，两文件的其他 XML 完全一致；没有残留网格引用。原件总质量为 `16.087 kg`。该 URDF 和先前 MuJoCo MJCF 来自不同官方仓库及版本，不能默认惯量完全一致；后续跨仿真器对照时需统一物理模型。

运行下一项检查：

```bash
sudo bash docker/check_go2_joints.sh
```

脚本复用已验证的 Isaac Gym 镜像，将本项目以只读方式挂载到 `/workspace`，无需重建镜像。`scripts/check_go2_joints.py` 用 GPU PhysX 导入单个 Go2，按名称建立 SDK2 → 仿真器关节索引，核对 12 个关节的上下限与力矩限幅、导入后的总质量和足端名称。机身固定，关闭重力和自碰撞，以隔离检查关节控制；不加入地面。状态张量必须位于 CUDA，位置驱动关闭，显式计算 `tau = clip(20 * (q_des - q) - 0.5 * dq, -tau_max, tau_max)`。每个 SDK2 关节依次增加 `0.05 rad`，其余关节保持初始角度，检查实际角度响应和跟踪误差。初始角度每腿为 `(0, 0.8, -1.5) rad`，这些增益及姿态仅为仿真关节检查参数。

已通过 Python 3.8 / Bash 语法检查。另在本机 MuJoCo 中加载该 URDF，固定基座、关闭重力与接触，核对 12 个自由度并执行同样的 12 次 PD 小阶跃；最大跟踪误差约 `0.000003 rad`。这个 CPU 检查用于检查姿态、参数和模型文件，不能替代 PhysX 中的质量/限位核对或 GPU 关节测试；MuJoCo 对固定基座及固定子体的处理也不同，不用其固定模型的质量和替代 URDF 总质量。

GPU 关节测试尚待使用者运行，预期最后出现：

```text
PASS: Go2 URDF import, mass/limits, SDK joint mapping and 12 GPU PD responses
```

日志保存在脚本打印的 `/tmp/wtw-go2-joints.*.log`。通过后再进行自由基座、有重力和地面接触的 PD 站立及动作方向可视化，M3 此时仍未全部完成。

1. 固定 Go2 模型来源与版本，核对 URDF/MJCF 的质量惯量、碰撞体、关节限位和足端名称。
2. 统一顺序为 SDK2 的 FR、FL、RR、RL，每条腿 hip、thigh、calf；通过名称映射仿真器内部索引。
3. 实现 `q_des = q_nominal + action_scale * action` 与 PD 力矩，按 Go2 的限制处理目标与力矩。
4. 核对重力、IMU/基座坐标系、足端接触、站姿和控制周期；用零动作和小幅动作观察响应。

产物：机器人配置、统一索引与动作变换、单机器人仿真脚本。

**验收：模型加载与站立检查通过，每个关节动作方向正确，无 NaN、异常穿透或无故出现的大力矩。** Go1 的 PD 增益与动作缩放只作参考，Go2 参数单独核对。

现有模型检查入口：

```bash
cd /home/bot/Project/wtw_go2
/home/bot/miniconda3/envs/MJX/bin/python -m scripts.test
```

默认模型位于项目内 `resources/robots/go2/mjcf/scene.xml`；其他环境使用安装了 MuJoCo 的 Python，也可传入 `--model /path/to/scene.xml`。平地场景由本项目编写，机器人 XML 与网格来自未修改的 Unitree 模型。当前 MJCF 关节顺序为 FL、FR、RL、RR，执行器顺序为 FR、FL、RR、RL，不能靠数组位置猜映射。

关节映射回归检查：

```bash
/home/bot/miniconda3/envs/MJX/bin/python -m unittest discover -s tests -v
```

## M4：实现可接入 PPO 的并行环境

1. 定义 `step/reset`、观测、奖励、真实终止、时间截断及日志接口，匹配选定版本的 RSL-RL。
2. 实现每个环境独立的命令、计时器、动作历史和重置；重置后不能混入上一回合的历史数据。
3. 校验观测缩放、动作分布、随机种子、分项奖励及设备位置；先用零动作和随机动作步进。
4. 扩展到小批量，核对环境之间没有状态串扰，时间截断用于正确的价值 bootstrap。

产物：`go2_gym/envs/`、观测/控制配置、环境检查入口。

**验收：无策略也能稳定采样与重置，形状、终止条件和索引检查通过。** 必要测试针对这些接口与状态边界。

## M5：先训练单一小跑基线

1. 保持平地、小范围速度指令和固定小跑条件，接入 PPO；奖励包含速度跟踪与必要的姿态、动作平滑、关节/力矩约束。
2. 保存配置、种子、代码提交号、checkpoint 和指标；观察分项奖励，避免只看总 reward。
3. 实现独立评估入口，加载 checkpoint 后用固定指令测试前进、侧移和转向。
4. 在长训练前把测试命令、回合长度、速度误差与跌倒率判据写进评估配置。

产物：`scripts/train.py`、`scripts/play.py`、`go2_gym_learn/` 中的训练实现和第一份可重复加载的策略。

**验收：策略能完成设定的低速平地测试；重启、加载和评估正常，误差与跌倒率达到事先确定的标准。** 不收敛时依次检查模型/PD、观测/重置、奖励与采样数据，再分析 PPO 更新。

## M6：加入 WTW 的行为条件

1. 加入 8 维行为参数：三项相位偏移、步频、机身高度、俯仰、站距和抬脚高度。
2. 实现相位时钟、期望接触时序、支撑/摆动奖励、姿态与足端轨迹奖励；核对总奖励组合。
3. 逐项扩大行为空间，训练同一策略响应 trot、pronk、pace、bound，并在回合内切换命令。
4. 绘制目标/实际足端接触、步频和姿态响应，检查行为条件有没有被策略忽略。

产物：`go2_gym/envs/` 中的步态、奖励和行为命令实现，以及对应回放程序。

**验收：同一个 checkpoint 表现出不同接触模式，改变频率、高度等指令能得到对应响应，切换过程可观察和量化。**

## M7：完成历史、估计、课程与随机化

1. 对齐论文的 30 步历史及网络结构，加入从可观测历史估计速度/摩擦的分支，训练时使用仿真真值监督。
2. 核对哪些量仅用于训练和 Critic，哪些进入部署 Actor；推理输入必须能由传感器、命令或历史得到。
3. 实现命令课程，逐步扩大速度和行为范围；加入质量、电机强度、关节偏置、摩擦/恢复系数及重力等随机化。
4. 每次改变一类设置，比较前后性能；完整配置固定后再运行多个随机种子。

产物：`go2_gym_learn/` 中的策略/估计网络，以及 `go2_gym/` 中的历史封装、课程和随机化配置。

**验收：完整策略能训练和部署式推理，历史重置正确，估计误差与各类命令表现有记录。** 原论文在平地训练，台阶等先留给泛化评估；训练地形变化属于后续扩展，需要单独标明。

## M8：定量评估和第二仿真器验证

1. 固定测试集，覆盖速度、步态切换、姿态调整、未用于训练的摩擦、台阶与推扰。
2. 比较固定步态与可调行为策略，再做历史/估计模块对照；训练预算允许时关键对比使用 3 个随机种子，报告差异。
3. 报告速度误差、成功率、跌倒率、接触一致性、动作/力矩和控制延迟；机械功率明确计算方式，不当作电池功耗或电机发热。
4. 在 MuJoCo 中复用同一观测、归一化、关节顺序、历史初始化与策略频率，核对导出策略的输出。

产物：评估配置、CSV/JSON 指标、图和视频；必要结论更新本页。

**验收：能用数据说明行为调节的作用；第二仿真器上控制接口一致，关键差异已定位。**

## M9：SDK2 与实机分级验证

1. 先读取 IMU、关节位置/速度与状态，核对符号、单位、顺序、时间戳和接收频率。
2. 确认这台 Go2 的低层控制模式、控制权与退出方式；实现限幅、命令超时回退和急停处理。
3. 悬空检查关节方向和小幅目标跟踪，再进行站立与低速单一小跑，逐步尝试行为调节。
4. 保存状态、动作、延迟和终止原因，用日志比较仿真/实机差异。

产物：`go2_gym_deploy/`、SDK2 配置、推理入口和实机日志。

**验收：从只读到动作测试逐级通过，实机输入与仿真定义一致，通信中断能触发预定回退。**

## 目录和文档约定

目录职责与 Go2 参考仓库对应。当前已建立下面的主要包和模型检查入口，训练、回放与部署实现会随阶段加入：

```text
wtw_go2/
├── README.md                 # 项目介绍和文档入口
├── REPRODUCTION.md           # 详细计划、学习安排、进度和资料
├── .gitignore
├── setup.py                  # 可编辑安装入口，MuJoCo 为模型检查的可选依赖
├── go2_gym/                  # 环境、机器人配置、奖励和工具
├── go2_gym_learn/            # PPO、策略网络与训练扩展，目前为包入口
├── go2_gym_deploy/           # 推理与 SDK2 部署，目前为包入口
├── scripts/                 # 当前提供 test.py；训练和回放入口后续加入
├── resources/               # Go2 MJCF、网格、来源校验和许可证
├── tests/                    # 索引、历史、重置、相位等必要测试
└── references/               # 下载的本地原文 PDF，不推送
```

M2 再加入 `docker/` 下的构建文件；训练时生成的 `outputs/` 保存日志、权重、图和视频，不推送。`go2_gym_learn` 与 `go2_gym_deploy` 目前只是命名空间，导入它们不会启动训练或连接机器人。

```text
参考仓库模块         本项目对应模块
go2_gym              go2_gym
go2_gym_learn        go2_gym_learn
go2_gym_deploy       go2_gym_deploy
scripts             scripts
resources           resources
```

每次推进一个可验收的小步骤：读必要原理 → 写代码 → 检查结果 → 提交代码 → 更新本页进度。环境安装、模型检查可以交替推进；进入训练前必须先完成对应验收。

每个实验的 `outputs/<run>/` 保存 `config.yaml`、`metadata.json`（代码提交号、种子、依赖和设备信息）、`metrics.csv` 及权重。完整 checkpoint 和视频后续按需放 GitHub Releases 或独立存储。计划与工作记录继续更新本文件，不另外建立 `PLAN.md`、`PROGRESS.md`、学习日报或每阶段 README。

## 参考资料与 50 系教程记录

- [论文：Walk These Ways](https://proceedings.mlr.press/v205/margolis23a/margolis23a.pdf)：方法与实验的主要依据，Go2 的机器人参数与论文 Go1 参数分别核对。
- [原始 WTW 仓库](https://github.com/Improbable-AI/walk-these-ways)：核对训练结构、相位、奖励与课程；基于 Isaac Gym、legged_gym 和 RSL-RL。
- [Teddy-Liao Go2 版本](https://github.com/Teddy-Liao/walk-these-ways-go2)：核对模型和 SDK2 接入差异。
- [RSL-RL](https://github.com/leggedrobotics/rsl_rl)：主线与历史版本的 Python/API 要求不同，依赖版本由 M2 验证后固定。
- [NVIDIA Isaac Gym 状态说明](https://developer.nvidia.com/isaac-gym/download)：Preview 4 已停止官方支持。
- [Qonsunday G1 教程](https://github.com/Qonsunday/g1_RL_tutorial)：用于 50 系环境参考，以下两份原文保留在本地。

| 原文 | 本地文件 | Git blob SHA-1 |
| --- | --- | --- |
| 训练流程，16 页 | [宇树g1强化学习教程（一）训练流程.pdf](references/g1_RL_tutorial/宇树g1强化学习教程（一）训练流程.pdf) | `b10bb81a15ee1390882fb9806374aeb088886492` |
| Docker 搭建，11 页 | [宇树G1强化学习教程（二）docker搭建.pdf](references/g1_RL_tutorial/宇树G1强化学习教程（二）docker搭建.pdf) | `46f849f6554922ca822491a9d4b77303499506f7` |

下载固定在上游提交 `95837ab9ecb77a703b861e9739d74b02e6d2833d`，两份 Git blob 哈希已核对。PDF 被 `.gitignore` 排除，换电脑可从上游该提交获取。

作者自述使用 RTX 5060 Ti、Ubuntu 22.04；第 7、9 页截图展示约 13.6 万 steps/s、40,000 次迭代、约 39 亿步和 7 小时 42 分钟的 G1 训练记录。这是作者环境的训练证据，PDF 未同时展示 GPU PhysX/pipeline 启动日志，本项目仍需 M2 验收。

教程路线为 CUDA 12.8、Python 3.8、修改并编译 PyTorch 2.3.1、Isaac Gym Preview 4、RSL-RL v1.0.2 与 Unitree G1 环境。原文没有可直接构建的 Dockerfile；部分正文写 CUDA 12.2，而拉取命令使用 12.8，搭建时以核对后的实际版本为准。

原文修改 `pytorch/Dockerfile` 的架构变量，对其实际执行的 `python setup.py bdist_wheel` 路径不直接生效；构建时导出的变量和 `select_compute_arch.cmake` 补丁才需要验证。将所有未知架构映射到 12.0 的补丁要限于本次显卡与源码版本。真实 CUDA 运算、GPU PhysX 连续步进与训练采样分别验证并记录。
