# Walk These Ways on Go2：历史复现计划与工作记录

> 历史学习与实验记录。当前功能、默认配置和使用命令以根目录 [英文 README](../README.md) / [中文 README](../README.zh-CN.md) 及代码为准；早期路径与参数按当时状态保留。检查工具现位于 `scripts/diagnostics/`，本地 SDK/参考源码现位于 `resources/local/`，来源清单位于 `docs/references/`。

使用 RTX 5070 Ti 和已开放低层控制的 Go2 Air，逐步实现 Walk These Ways（WTW）的训练、评估与部署。自己实现机器人环境、观测与动作接口、奖励、行为条件、策略扩展和 SDK2 部署；PPO 初期采用固定版本的 RSL-RL，原仓库用于核对方法与接口。

本文件集中维护详细计划、进度、学习安排、本地环境记录和参考资料；根目录 `README.md` 为英文项目首页，`README.zh-CN.md` 提供对应的中文说明，两者只介绍项目与使用方法。目录职责沿用 Go2 参考项目，训练配置放在对应的 Python 配置模块，实验配置快照写 JSON，结果写 CSV/JSON，构建方法写 Dockerfile 和脚本。

## 2026-11-07：当前对齐版本

当前训练实现标记为 `wtw-go2-native-v1`。对照原版 WTW `0e7236bdc81ce855cbe3d70345a7899452bdeb1c` 与 Teddy WTW-Go2 `d00320778c61567379b4a304047955c0c0dcae43`；共同方法保持一致，机器人型号相关的冲突配置采用 Teddy Go2 版。以下早期规格和里程碑保留为学习过程记录，不再代表当前训练默认值。

- 训练观测、动作、目标与历史使用模型导入顺序；Go2 原生足序为 FL、FR、RL、RR。SDK 的 FR、FL、RR、RL 顺序仅用于硬件映射和带名称的诊断输出。
- 十五维命令在完整课程网格中统一抽样，四个类别顺序为 pronk、trot、pace、bound；pace 对应第 6 列，bound 对应第 7 列。课程种子 100，各行为维度当前各一个区间，速度网格为 21×1×21。
- 每个控制步依次执行物理、命令重采样、步态相位、结束判断、奖励、回合重置、观测拼接、历史更新。全量 `reset()` 会再执行一个零动作控制步；局部回合重置保留执行器、目标、当前动作与接触历史，清空延迟队列和指定的 last-action 缓冲区。
- 物理步长 0.005 s，控制间隔 0.02 s，延迟队列 6 个物理步；使用参考执行器网络。备用 P 分支采用 Teddy 的 kp=25、kd=0.6。
- 地形采用 Teddy 的 30×30 个 1 m 平地块、0.1 m 网格和中央出生区域，关闭边界传送；持续高速运行可能出界。
- 默认训练启用参考关节姿态、四步态命令课程、完整行为参数采样、观测噪声及初始状态随机化。域随机化的现有实现保持原样，本轮不扩展。
- 已通过 CPU 对照：相同随机状态下的十五维命令/类别/课程更新、四足时钟、19 项奖励、PPO/CSE 数值更新，以及训练/重置和 SDK 诊断映射。GPU PhysX 验收待在宿主机执行；当前工具环境无法连接 NVIDIA 驱动。
- 新配置与权重保存实现版本标记。旧 SDK 排列权重不能直接续训、回放或并行评测，入口会明确拒绝。

训练依赖的上游执行器模型随源码保存在 `resources/actuator_nets/unitree_go1.pt`，与[原版 WTW 固定版本的文件](https://github.com/Improbable-AI/walk-these-ways/blob/0e7236bdc81ce855cbe3d70345a7899452bdeb1c/resources/actuator_nets/unitree_go1.pt)逐字节一致，Git blob SHA-1 为 `31b05a9c66744ad44bf5a9c35a4be3340d16c93c`。其上游 MIT 许可保存在同目录的 `LICENSE`；这是训练依赖资源，项目训练生成的策略权重仍由 Git 忽略。

从头训练 4096 环境、3000 次迭代：

```bash
sudo bash docker/train.sh --num-envs 4096 --iterations 3000
```

## 早期进度记录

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

2026-10-28 时工作为 M1 的复现规格整理：M2 已验收，PPO / RSL-RL 已完成基础讲解与最小 GPU 更新练习；当时整理了下方规格 v0.1，M3 关节检查暂缓执行。该段为历史记录，当前实现以本页 2026-11-07 条目及 Python 配置为准。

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
- [x] 整理 Go2 复现规格 v0.1：目标、接口、初始参数、评估门槛及与参考方法的差异。
- [ ] 使用者理解规格中的观测、动作、坐标系与终止接口；模型和实机参数随 M3/M9 实测后冻结。M1 整体仍未标记完成。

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

### Go2 复现规格 v0.1（2026-10-28）

复现规格约定“做出什么、输入输出是什么、怎样判断完成”。下列“初始值”用于后续实现与仿真调试；尚未经过 Go2 自由基座站立、训练或实机验收。模型来源、关节顺序等已有证据的约定保持固定；增益、站姿和训练权重按阶段验证，修改时保存配置版本及原因。

#### 1. 目标、参考版本与完成范围

| 阶段 | 要实现的结果 | 完成证据 |
| --- | --- | --- |
| 基础版本：M3–M5 | 自己实现 Go2 环境，使用 RSL-RL PPO 从随机初始化训练低速平地固定小跑 | 模型/PD 检查、可恢复的训练、独立评估和接触时序图 |
| WTW 版本：M6–M7 | 一个策略通过速度和行为命令表现出 trot、pronk、pace、bound；加入历史、适应模块、课程与域随机化 | 同一个 checkpoint 完成行为调节与切换，估计误差和分项指标可查 |
| 迁移与评估：M8–M9 | 对齐 MuJoCo 推理接口，在自己的 Go2 上完成低速控制及逐步行为调节 | 仿真/实机日志、指标和视频；实际支持的指令范围单独记录 |

基础版本用于打通训练链路。完成 WTW 版本还需要历史输入、行为奖励和适应模块；单一小跑训练成功只完成基础版本。论文使用 Go1，本项目使用 Go2，结果按 Go2 平台复现报告；论文的高速、台阶、推扰等实验分别评估，不把全部演示作为首个版本的验收条件。

方法依据为[论文第 3 节](https://proceedings.mlr.press/v205/margolis23a/margolis23a.pdf)。发布代码固定核对原项目提交 [`0e7236b`](https://github.com/Improbable-AI/walk-these-ways/tree/0e7236bdc81ce855cbe3d70345a7899452bdeb1c) 和 Go2 参考提交 [`d003207`](https://github.com/Teddy-Liao/walk-these-ways-go2/tree/d00320778c61567379b4a304047955c0c0dcae43)；路径记录在 `references/wtw_sources.json`。原代码使用 `go1_gym_learn/ppo_cse` 的扩展实现，包含历史和适应模块。我们先用官方 RSL-RL `v1.0.2` 接基础版本，再自行实现这些扩展。

#### 2. 已验证的软件环境

| 项目 | 固定基线 | 已验证范围 |
| --- | --- | --- |
| 宿主机 | Ubuntu 24.04.4，RTX 5070 Ti，驱动 580.178.04 | GPU 查询及容器透传 |
| 容器 | Ubuntu 22.04，Python 3.8.18，NumPy 1.23.5，CUDA 12.8 | 原生 SM120 内核 |
| PyTorch | 自编译 `2.3.1+cu128sm120` | CUDA 运算、反向传播、Adam、CUDA 扩展 |
| 仿真 | Isaac Gym Preview 4，GPU PhysX + GPU pipeline | 1/16/128 个简单刚体环境；Go2 关节检查待运行 |
| 初期 PPO | RSL-RL `v1.0.2`，提交 `2ad79cf` | 最小速度任务的一轮 GPU 采样与更新 |
| 第二仿真器 | MuJoCo；训练迁移时记录实际版本 | 当前仅模型映射与固定基座 CPU 关节预检查 |

后续训练复用镜像 `wtw-go2:isaacgym-p4-cu128-py38`。每次实验记录镜像 ID、源码提交和配置快照；换环境须重新通过相应检查。

#### 3. 机器人、坐标系与单位

- 平台：12 个驱动关节的 Go2；所有策略关节向量统一为 `FR → FL → RR → RL`，每腿 `hip → thigh → calf`。所有四足向量也按此腿序，通过名称映射仿真索引。
- 模型：Isaac Gym 使用 `resources/robots/go2/urdf/go2_visual.urdf`，简化显示可使用同物理参数的 `go2_primitives.urdf`。当前物理模型对齐 WTW-Go2，总质量为 `15.019 kg`，开启自碰撞；足端固定关节合并时要显式保留足端或计算其偏置，不能直接把小腿质心当成足端。
- 当前 MuJoCo 模型与 URDF 来自不同来源版本，物理参数不能视为一致。M8 先统一质量、惯量、关节几何及碰撞设定，再分析求解器差异。
- 世界系 z 向上；机身系 x 向前、y 向左、z 向上。速度命令采用机身平面方向：正 `vx` 前进、正 `vy` 左移、正 `wz` 左转。线速度 m/s，角度 rad，角速度 rad/s，力矩 N·m。
- 策略使用机身系的单位重力方向 `g_body = R_world_to_body × [0, 0, -1]`；水平姿态约为 `[0, 0, -1]`，不直接拼接带线加速度污染的原始加速度计数值。
- 仿真器/SDK 的四元数统一经适配器转为内部 `xyzw`，再进行旋转计算；SDK 原始顺序和 IMU 安装方向在只读实机阶段实测核对。

#### 4. 动作与控制周期

策略输出为无量纲的 12 维关节位置偏置，控制链路定义为：

```text
a_raw：高斯策略采样的原始动作，PPO 保存它及其 log_prob
a_exec = clip(a_raw, -clip_actions, clip_actions)
q_target = clip(q_nominal + action_scale * hip_factor * a_exec, q_lower, q_upper)
tau = clip(kp * (q_target - q) - kd * dq, -tau_limit, tau_limit)
```

`hip_factor` 在 hip 关节为 0.5，其余为 1。模型硬限位用于目标限幅；软限位另作奖励。执行动作限幅后，PPO 仍对保存的原始采样动作计算概率比，不能把裁剪后的值替换进旧采样记录。

| 参数 | 基础版本初始约定 | 状态 |
| --- | --- | --- |
| 仿真时间步 `sim_dt` | `0.005 s`，substeps=1 | 参考原配置，待 Go2 仿真验证 |
| 策略间隔 | decimation=4，即 `0.02 s / 50 Hz` | 每个物理步重算 PD，目标在 4 步内保持 |
| 动作缩放 | `0.25 rad`，hip 再乘 0.5 | 参考值，记录目标/力矩饱和比例 |
| `clip_actions` | 10，观测中的历史动作采用 `a_exec` | 参考训练配置；目标另受关节限位约束 |
| PD | `kp=20 N·m/rad`，`kd=0.5 N·m·s/rad` | M3 起始值，站立后再冻结 Go2 值 |
| `q_nominal` | 当前每腿 `(0, 0.8, -1.5) rad` | 仅用于已有关节检查；M3 站立后确认训练站姿 |
| 电机限幅 | 按名称读取 URDF effort 和关节范围 | 实机能力及配置须另核对，不能据 URDF 推定 |

M3 隔离关节检查使用 `0.002 s`，这是检查脚本自身的参数，不能当作训练周期。上游训练入口会把配置中的 P 控制覆盖为 `actuator_net`；基础版本明确使用显式 PD。后续若采用执行器模型，须单独验证 Go2 适用性并记录为模型变更。来源：[原项目控制配置](https://github.com/Improbable-AI/walk-these-ways/blob/0e7236bdc81ce855cbe3d70345a7899452bdeb1c/go1_gym/envs/go1/go1_config.py)、[训练入口](https://github.com/Improbable-AI/walk-these-ways/blob/0e7236bdc81ce855cbe3d70345a7899452bdeb1c/scripts/train.py)。

#### 5. 基础版本观测：46 维

在决策时刻 t，Actor 和 Critic 初期使用相同的 `[N, 46]` 观测，不使用历史窗口或额外特权输入。速度真值用于奖励和评估。各项索引为 Python 左闭右开切片：

| 索引 | 内容 | 维度 | 来源/缩放 |
| --- | --- | --- | --- |
| `0:3` | 机身系单位重力方向 | 3 | 姿态旋转计算，乘 1 |
| `3:6` | `[vx_cmd, vy_cmd, wz_cmd]` | 3 | 命令分别乘 `[2, 2, 0.25]` |
| `6:18` | `q - q_nominal` | 12 | SDK 顺序，乘 1 |
| `18:30` | `dq` | 12 | SDK 顺序，乘 0.05 |
| `30:42` | 上一次执行动作 `a_exec[t-1]` | 12 | 无量纲，动作缩放前的裁剪值 |
| `42:46` | 四足相位时钟 | 4 | SDK 腿序，各足 `sin(2*pi*phase)` |

合计 `3+3+12+12+12+4=46`。固定小跑也保留时钟，便于策略跟踪指定接触节奏。没有单独的机身线/角速度观测；若加入陀螺仪、速度估计等输入，必须更改观测版本与索引，不能继续标记为 46 维。

检查接口时关闭观测噪声；基础训练拟对重力方向、关节位置、关节速度分别加均匀噪声 `±0.05`、`±0.01 rad`、`±1.5 rad/s`，先加物理量噪声再做上述缩放。命令、动作历史和时钟不加噪声；最终统一裁剪到 `[-100, 100]`。评估默认关闭观测噪声，鲁棒性评估单独开启；本版不使用在线均值/方差标准化。

#### 6. 命令与 WTW 版本观测

基础速度范围拟定为 `vx∈[-0.5,0.5] m/s`、`vy∈[-0.2,0.2] m/s`、`wz∈[-0.5,0.5] rad/s`；每 10 s 重采样一次，单回合上限 20 s。固定 trot、3 Hz、占空比 0.5；初始机身目标高度 0.30 m、俯仰 0、站距 0.25 m、抬脚目标 0.08 m，均待模型可达性验证。基础检查先使用零命令与固定指令，再启用随机采样。

论文把任务定义为 3 维速度命令，把行为定义为 8 维参数：三项相位、步频、机身高度、俯仰、站距、抬脚高度。发布代码的内部命令为 **15 维**，还含占空比、roll、站长和辅助系数。WTW 阶段按代码字段建立内部适配，面向用户保留上述 8 个行为自由度，其余字段固定：

| 内部命令索引 | 含义 | 初期处理 |
| --- | --- | --- |
| `0:3` | vx、vy、wz | 速度命令 |
| `3` | 机身高度偏置 | `h_target - h_reference`；先冻结高度基准，再转换 |
| `4` | 步频 | 初始 3 Hz，M6 逐步覆盖 2–4 Hz |
| `5:8` | gait_phase、gait_offset、gait_bound | 根据足端接触语义映射论文相位 |
| `8` | 支撑占空比 | 固定 0.5 |
| `9` | 抬脚高度 | 初始 0.08 m，逐步扩大并验证 |
| `10`、`11` | pitch、roll | pitch 可调，roll 固定 0 |
| `12`、`13` | 站距、站长 | 站距可调；站长初始 0.40 m，待 Go2 验证 |
| `14` | 辅助奖励系数 | 初期固定，不作为用户行为自由度 |

代码三项相位和论文三项相位的排列并不完全相同。M6 以 SDK 腿序定义接触组合：trot 为 FR/RL 同相、FL/RR 同相；pace 为 FR/RR 同相、FL/RL 同相；bound 为 FR/FL 同相、RR/RL 同相；pronk 四足同相。以接触图验证适配，不直接复制相位三元组或足端数组下标。

发布代码的单帧 70 维观测由 `重力3 + 命令15 + 关节位置12 + 关节速度12 + 前两次动作24 + 时钟4` 组成；顺序依次为 `0:3 / 3:18 / 18:30 / 30:42 / 42:54 / 54:66 / 66:70`。其中最新动作历史仍为 `a_exec[t-1]`。命令缩放按上游字段逐项核对并写入配置，不从 46 维版直接套用全部缩放。来源：[观测拼接与命令缩放](https://github.com/Improbable-AI/walk-these-ways/blob/0e7236bdc81ce855cbe3d70345a7899452bdeb1c/go1_gym/envs/base/legged_robot.py)。

WTW 版本历史窗口拟定为 30 帧（含当前帧，按从旧到新排列），得到 `[N, 30, 70]`，展平为 `[N, 2100]`。每次 reset 清零旧帧，在最新位置填入初始观测；前两次动作清零，相位重置。历史只在策略时刻推进一次，调用读取接口不推进历史。同一约定用于 MuJoCo 和实机。

#### 7. 环境 step、终止与重置接口

基础版本匹配 RSL-RL v1.0.2：

```text
step(actions[N,12]) -> obs[N,46], privileged_obs=None,
                       rewards[N], dones[N], infos
reset() -> obs[N,46], privileged_obs=None
```

连续张量为 `float32/cuda:0`，`dones` 为 bool；接口属性提供 `num_envs`、`num_obs=46`、`num_privileged_obs=None`、`num_actions=12`、`episode_length_buf`、`max_episode_length`。`get_observations()` 只读，重复读取不改变计时器或动作历史。

一次 step 按“执行动作 → 4 次物理步与 PD → 读取末状态 → 计算奖励/终止 → 保存终止前观测 → 重置结束的环境 → 生成返回观测”处理。`dones = terminated | truncated`：机身撞地、机身高度低于初始判据 0.12 m，或倾斜超过初始判据 1.2 rad，视为真实终止；达到外部 20 s 上限且未真实终止，视为时间截断。判据在 M3/M4 根据站姿验证；非有限状态/动作作为运行错误中止并报告，不作为正常训练样本继续。

`infos` 提供 `time_outs`、终止原因、结束环境的 reset 前观测及其 env_ids，并提供分项回合统计。真实终止不 bootstrap；时间截断使用 reset 前最终状态的价值。RSL-RL v1.0.2 的原处理使用保存的 `V(o_t)` 近似补偿，接入时在本项目适配层修正为最终状态价值，并确保仅补偿一次；不能直接把 reset 后观测用于 bootstrap。每次 reset 只清理对应环境的动作、历史、相位和计时器。

#### 8. 奖励与 PPO 初始配置

基础版本先用 `reward_step = policy_dt * sum(weight_i * term_i)`，每个权重只乘一次 `policy_dt=0.02`；不额外截断总奖励。第一版拟采用以下分项，权重是调试起点，训练前冻结到实际配置：

| 分项 | 未加权公式/定义 | 初始权重 |
| --- | --- | --- |
| 平面速度跟踪 | `exp(-||v_xy-c_xy||^2/0.25)` | 1.0 |
| 转向跟踪 | `exp(-(wz-c_wz)^2/0.25)` | 0.5 |
| 机身高度 | `(h-0.30)^2` | -10 |
| 机身倾斜 | `g_body.x^2+g_body.y^2` | -5 |
| 非期望机身运动 | `vz^2`；`wx^2+wy^2` | -2；-0.05 |
| 力矩、关节加速度 | `sum(tau^2)`；`sum(((dq-dq_prev)/policy_dt)^2)` | -1e-4；-2.5e-7 |
| 动作变化 | `sum((a_exec[t]-a_exec[t-1])^2)` | -0.01 |
| 软关节限位 | 到居中 90% 关节区间的越界距离之和 | -10 |
| 非足端接触 | thigh/calf 接触数量；初始接触阈值 1 N | -1 |
| 固定小跑时序 | 支撑期惩罚足端速度，摆动期惩罚足端接触力 | 两项各 4，函数取非正值 |

时序项按 `-mean(C*(1-exp(-||v_foot||^2/10)))` 和 `-mean((1-C)*(1-exp(-||F_foot||^2/100)))` 定义，`C∈[0,1]` 为平滑期望支撑状态；速度为足端世界系速度，力为接触合力，四足取平均。所有分项记录原始值、加权值和回合均值，检查量纲及饱和。步态核对使用接触图，不能只看总奖励。

M6 再加入行为条件下的高度、俯仰、抬脚、Raibert 足端目标和二阶动作平滑，并核对上游的正负奖励指数组合。论文写作 `r_task * exp(c_aux*r_aux)`，发布代码为 `r_pos * exp(r_neg/sigma_rew_neg)`，且分项已有 dt 缩放；它们的常数含义与正负分组需要按实际公式转换。基础线性奖励是明确的阶段简化，不能将论文表中权重直接当作代码配置值。来源：[上游奖励实现](https://github.com/Improbable-AI/walk-these-ways/blob/0e7236bdc81ce855cbe3d70345a7899452bdeb1c/go1_gym/envs/rewards/corl_rewards.py)、[总奖励组合](https://github.com/Improbable-AI/walk-these-ways/blob/0e7236bdc81ce855cbe3d70345a7899452bdeb1c/go1_gym/envs/base/legged_robot.py)。

| PPO 设置 | 基础版本初始值 |
| --- | --- |
| Actor / Critic | MLP `[512,256,128]`，ELU，Actor 12 维高斯均值，Critic 1 维价值 |
| 探索 | 每关节可学习标准差，初始 1.0 |
| Rollout | 每环境 24 个策略步，即 0.48 s；不是完整 episode |
| 更新 | 5 epochs × 4 mini-batches，每轮 20 次 Adam 更新 |
| 优化 | lr=1e-3，adaptive KL 调度，desired_kl=0.01，max_grad_norm=1 |
| GAE / clip | gamma=0.99，lambda=0.95，clip=0.2，启用 value clip |
| 损失 | value_loss_coef=1，entropy_coef=0.01 |
| 并行规模 | 接口检查 1/16/128；训练先 512，再按显存与吞吐测试 1024/2048 |
| 随机种子 | 调试 0；最终关键比较 0/1/2，分别保存结果 |

并行环境数通过 Go2 实际吞吐、显存和稳定性确定，简单刚体的 128 环境通过不能证明 Go2 2048 环境已可用。评估使用动作均值，单独关闭探索；`eval()` 或 `inference_mode()` 自身不改变 `act()` 的采样行为。

WTW 版本在上述 PPO 基础上扩展历史和适应模块。发布代码配置的特权目标为 2 维“摩擦、恢复系数”，适应模块 `[256,128]` 从历史回归该目标；Actor 使用历史和估计值，Critic 使用历史和仿真真值。论文文字描述的估计量是“机身速度、摩擦”，与此代码配置有差别。第一份完整实现按发布代码的 2 维配置对齐，并在结果中记录这一差别；论文描述的估计配置需要另立明确实验，不能混称为同一实现。来源：[训练开关](https://github.com/Improbable-AI/walk-these-ways/blob/0e7236bdc81ce855cbe3d70345a7899452bdeb1c/scripts/train.py)、[Actor/Critic](https://github.com/Improbable-AI/walk-these-ways/blob/0e7236bdc81ce855cbe3d70345a7899452bdeb1c/go1_gym_learn/ppo_cse/actor_critic.py)。

#### 9. 验收与实验记录

以下数值是本项目拟定的工程门槛，尚未达成，也不是论文报告值。评估脚本与阈值在首轮长训练前冻结；更改时保留旧测试结果及原因。

- M3：12 个固定基座关节小阶跃通过后，在有重力、平地、自由基座条件下，零策略偏置 PD 站立 10 s，无非有限状态、机身触地或持续关节限位饱和；模型和控制参数写入实际配置。
- M4：128 个 Go2 环境累计至少 10,000 次策略 step，覆盖逐环境 reset、整批 reset、真实终止和时间截断；无状态串扰、历史跨回合污染或重复 bootstrap。保存终止原因计数和接口检查结果。
- M5：固定 7 条命令 `[vx,vy,wz]`：`[0,0,0]`、`[±0.3,0,0]`、`[0,±0.15,0]`、`[0,0,±0.3]`，每条 10 个独立初始状态，各 20 s。初始分布固定为 M3 站姿、机身水平、零速度，加关节均匀扰动 ±0.02 rad、xy 位置 ±0.05 m；固定评估种子 1000，与训练种子分开。
- M5 统计：每次前 2 s 为过渡期；其后平面速度向量误差 RMSE 目标 ≤0.15 m/s，yaw 速度 RMSE ≤0.20 rad/s；整体完整存活率目标 ≥95%，同时列出每条命令的误差和失败数。失败回合单列存活时间，不能悄悄从误差统计中删掉；保存可用区间误差与样本时长。固定小跑还须提供四足目标/实际接触图。
- M6：同一 checkpoint 在上述速度集合下分别测试四种步态，并执行每 5 s 一次的步态切换序列；报告分步态存活率、速度误差和四足接触图。频率命令 2/3/4 Hz 的实测频率相对误差目标 ≤10%（逐步态报告）；高度、俯仰、站距、抬脚量分别报告目标与实际值，不只检查视觉差异。
- M7–M8：记录适应模块回归误差和历史 reset 检查；完整/固定行为对照固定训练预算，关键比较使用 3 个训练种子。推扰、台阶、不同摩擦等泛化任务另写明确幅值与场景参数，再报告结果。
- M9：先核对实机只读状态与控制周期，再逐步进行动作验证；限幅、控制权切换、命令超时和退出行为由部署配置定义。实机验收范围根据已验证能力单独冻结，不直接沿用仿真全范围。

记录至少包括 `config.yaml`、`metadata.json`、`metrics.csv`、checkpoint、评估命令与视频。metadata 记录训练/评估种子、代码提交、观测版本、模型哈希、软件/镜像版本、环境数和采样步数。checkpoint 保存网络、优化器、迭代数及课程状态，恢复训练时一并恢复随机数状态。指标包括速度误差、存活率、终止原因、接触时序、目标/力矩饱和比例和推理耗时。

机械功率分别记录 `sum(tau*dq)`（有符号净机械功率）、`sum(abs(tau*dq))`（绝对机械功率）和 `sum(max(tau*dq,0))`（正机械功率），时间平均使用固定评估窗口；三者不能混用，也不等于电池电功率或电机热损耗。

#### 10. 进入后续阶段前需要落实的参数

| 落实阶段 | 待确认事项 | 落地位置 |
| --- | --- | --- |
| M3 | Go2 导入后质量/限位、足端位置、训练站姿、PD、接触与周期 | `go2_gym/envs/go2/go2_config.py` 与模型检查 |
| M4 | 46 维拼接、缩放/噪声、step 时序、reset、最终观测与 bootstrap 适配 | 环境实现及实际基础配置 |
| M5 | 奖励权重、PPO 配置、实际并行规模、评估协议 | 训练/评估入口及配置快照 |
| M6–M7 | 15 维命令映射、70 维观测、历史、行为奖励、课程与随机化范围 | `go2_gym/`、`go2_gym_learn/` |
| M8–M9 | 两仿真器模型一致性、实机 IMU、SDK 映射、PD 与部署周期 | 模型资源、部署配置和状态日志 |

**M1 验收：能说明训练循环，并能解释这份规格的观测、动作、时序和终止定义。** 配置模块随实现创建；规格初始值的整理完成不代表对应控制器或训练已完成。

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

`scripts/prepare_go2_urdf.py` 从保留的官方原件生成 `go2_visual.urdf` 和 `go2_primitives.urdf`。物理参数对齐 Teddy WTW-Go2（`d003207`）及 `ak1raljl/quadruped_trot`（`fc3d385`）的 Go2 URDF：移除 12 个额外固定转子 link 及无质量的前相机 link/对应关节，大腿碰撞盒长度设为 `0.110 m`，四个膝关节力矩/速度上限设为 `35.55 N·m / 20.07 rad/s`，总质量为 `15.019 kg`；共同 link 的惯量、关节安装位置及角度范围保持一致。环境及模型检查脚本开启自碰撞。视觉版继续使用本地 DAE，简化版以碰撞几何显示；`go2_source.urdf` 保留官方原件（`16.087 kg`）及原哈希。该 URDF 和先前 MuJoCo MJCF 的物理参数不能默认一致；后续跨仿真器对照时需统一物理模型。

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

2026-11-03：训练入口已接入 `--gaitwise-curricula`，开启后均匀选择 trot、pace、bound、pronk，并分别维护三维速度命令课程。每次换命令先按旧步态更新成绩，再采样新步态及速度；checkpoint 按步态名称保存课程权重和随机状态。观测保持 70 维、历史保持 30 帧。独立课程更新、相位映射、选定环境重置与历史清理、保存和训练参数接线已通过 CPU 逻辑检查；GPU 多步态训练和回放效果待验证。

1. 加入 8 维行为参数：三项相位偏移、步频、机身高度、俯仰、站距和抬脚高度。
2. 实现相位时钟、期望接触时序、支撑/摆动奖励、姿态与足端轨迹奖励；核对总奖励组合。
3. 逐项扩大行为空间，训练同一策略响应 trot、pronk、pace、bound，并在回合内切换命令。
4. 绘制目标/实际足端接触、步频和姿态响应，检查行为条件有没有被策略忽略。

产物：`go2_gym/envs/` 中的步态、奖励和行为命令实现，以及对应回放程序。

**验收：同一个 checkpoint 表现出不同接触模式，改变频率、高度等指令能得到对应响应，切换过程可观察和量化。**

## M7：完成历史、估计、课程与随机化

1. 实现 30 帧历史及适应模块，先对齐发布代码的摩擦/恢复系数 2 维监督目标与网络结构；论文描述的速度/摩擦估计配置作为差异单列，详见 M1 规格。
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

## 仿真回放：可选手柄

当前训练与回放直接调用 Isaac Gym，不依赖 ROS2。固定命令回放支持 `--vx`、`--vy`（左为正，m/s）、`--yaw-rate`（左转为正，rad/s），可以组合使用；指定任一项时，其余未指定的速度自动归零。例如 `--vy 0.3` 为纯左移，`--yaw-rate -0.5` 为原地右转。添加 `--gamepad` 才读取手柄并向 Docker 映射指定输入设备，与固定速度参数互斥，无需重建镜像。

回放默认在查看器左上角显示信息区：控制模式、步态、目标步频、目标站距/站长、目标抬脚高度，以及 `CMD`（目标）/`ACT`（实际）的机身坐标系 `vx/vy/wz`、机身高度和 pitch。速度单位分别为 m/s、m/s、rad/s；长度用 cm，pitch 用度，`UP+` 表示抬头为正，实际 Euler pitch 转成同一约定后显示。机身高度显示绝对高度（参考高度加命令偏移），抬脚高度显示命令值，不把它当作实测抬升峰值。手柄模式用黄色 `EDIT` 行标出正在调整的参数、数值和训练范围，并显示按键提示。文字采用 Pillow 内置的 20 像素 TrueType 字体，在查看器的 X11 子窗口中以二维图像显示，10 Hz 刷新，避免三维线段字体的断裂与锯齿。面板跟随查看器移动，鼠标输入区域为空，不拦截相机操作；不另开独立顶层窗口。依赖现有镜像中的 Pillow、libX11 和 libXext，可用 `--no-hud` 隐藏，无需重建 Docker。

二维面板通过进程 PID、新增可见窗口、窗口管理器客户端列表及查看器尺寸定位，不依赖窗口标题；首次绘制后再挂载，以兼容延迟创建/显示窗口的后端。已通过不含 gym 标题的真实 X11 窗口附着、像素回读、空鼠标输入区域、动态步态/站距更新和资源清理检查；回放逻辑通过 CPU 替代物检查，完整 GPU 查看器仍以实际回放为准。

- 先连接手柄，运行 `sudo python3 go2_gym/utils/gamepad.py --list` 查看 Linux event 设备。
- `sudo --preserve-env=DISPLAY,XAUTHORITY bash docker/play.sh --checkpoint outputs/go2_ppo/训练目录/model_3000.pt --frequency 2.5 --gamepad`：只有一个可读手柄时自动选择。手柄模式默认持续运行，关闭窗口或 Ctrl+C 退出；如需定时退出，显式添加 `--seconds 120`。固定命令模式默认运行 30 秒；`--seconds 0` 在两种模式下均表示不限时。
- 多个手柄时添加 `--gamepad-device /dev/input/eventN`，也可以使用 `/dev/input/by-id/` 下对应的稳定路径。
- 新的命令课程模型（训练配置 `command_curriculum=true`）：左摇杆前后控制 `vx`，左右控制 `vy`；右摇杆左右控制转向速度，左推为正（左转）。按本轮配置，完整命令范围为 `vx ∈ [-1, 1] m/s`、`vy ∈ [-0.6, 0.6] m/s`、转向速度 `∈ [-1, 1] rad/s`；这些是配置范围，实际跟踪能力仍需回放评估。
- 旧的仅前进模型继续只映射左摇杆前推；后拉归零，`vy` 和转向速度保持零。回中表示零速度命令，策略可能继续原地踏步。
- 手柄模式禁用回合超时和自动重置，跌倒后也等待手动重置。默认按 **Y**（Linux `BTN_Y=308`；原先使用的 `307` 为 `BTN_X`）将机器人恢复到初始位置、姿态，并清除策略历史；按住只重置一次。可用 `--gamepad-reset-button CODE` 更换按键。固定命令评估和训练保留原有回合超时及自动重置行为。
- 多步态模型（训练配置 `gaitwise_curricula=true`）可用十字键 **上=trot、右=pace、下=bound、左=pronk**，兼容 HAT0 轴和独立方向按键。切换时保留机器人状态与历史，立即更新当前观测中的相位命令；按 Y 重置后保留所选步态。固定回放或手柄初始步态可用 `--gait` 指定。旧的小跑模型不启用十字键步态切换。
- **X 循环选择参数，LB 减小、RB 增大**：顺序为站距、步频、抬脚高度、机身高度、pitch、站长，只列出该 checkpoint 训练过且范围可变的参数。默认先选站距，旧模型自动跳过未训练的参数。长度每次变化 1 cm、步频每次 0.1 Hz、pitch 每次 0.05 rad（约 2.9°），按住不连续触发，同时按下 LB/RB 互相抵消，所有调整限制在保存的训练范围。左上角 `EDIT` 与对应参数行用黄色提示当前选择；Y 重置保留全部行为命令与当前选择。默认 X/LB/RB 的 Linux 代码为 307/310/311，可用 `--gamepad-parameter-button`、`--gamepad-width-decrease-button`、`--gamepad-width-increase-button` 更换；后两项保留旧参数名，现在调整选中的行为参数。修改后立即刷新当前观测，不额外推进或清空历史。
- 步频采样模型还可直接用 **A 降低、B 增加**，每次 0.1 Hz，独立于当前 `EDIT` 选择。范围由该模型的 `gait_frequency_range` 决定，旧模型可以是 2～3 Hz，新联合采样模型为 2～4 Hz。可用 `--gamepad-frequency-decrease-button` 和 `--gamepad-frequency-increase-button` 更换默认 304/305，所有有效按键必须与重置、参数选择、调整按键及十字键互不冲突。
- 固定回放支持 `--frequency`、`--stance-width`、`--footswing-height`、`--body-height-offset`、`--body-pitch`、`--stance-length`，也可指定为手柄启动值。例如 `--body-height-offset -0.05` 在参考高度 0.30 m 时对应目标高度 0.25 m；`--body-pitch 0.2` 表示约 11.5° 抬头命令。采样模型限制在保存的范围，固定行为旧模型只接受其训练默认值。
- 可用 `--gamepad-max-vx 0.6 --gamepad-max-vy 0.3 --gamepad-max-yaw-rate 0.5` 限制三轴速度幅值，不能扩大该次训练配置的范围。手柄默认死区为 `0.08`，可用 `--gamepad-deadzone` 调整。
- 默认 Linux ABS 轴代码为前后 `1`（左 Y）、侧移 `0`（左 X）；转向轴根据设备能力优先选择有效的 RX/RY（`3/4`）摇杆组合，否则选择 Z/RZ（`2/5`）组合，启动时显示实际选用的轴编号。设备布局不同时可用 `--gamepad-axis`、`--gamepad-vy-axis`、`--gamepad-yaw-axis` 指定，方向相反时分别添加 `--gamepad-invert-axis`、`--gamepad-invert-vy-axis`、`--gamepad-invert-yaw-axis`。
- 回放结束统一输出三轴目标（手柄为平均目标）、实际平均速度和平均绝对跟踪误差（MAE）。统计覆盖整段回放，包含启动和重置后的恢复；切换步态后，`gait` 表示最后所选步态，`gait_switches` 记录切换次数，速度统计仍为整段混合结果。仅固定 `vy=0`、转向速度为零时附加直线漂移指标，主动侧移、转向时不以直线漂移作为误差。
- 手柄断开会结束回放。先连接好手柄，再启动回放容器；重新插拔后重新启动回放。
- 可添加 `--csv outputs/pace_tracking_6000.csv` 保存每个控制步执行动作前的状态，包含时间、回合步数、步态、目标站距（`stance_width`）、目标步频（`gait_frequency`）、三轴目标/实际速度、世界坐标速度、roll/航向角与四足接触状态。腿序为 FR、FL、RR、RL，接触按竖直接触力超过配置阈值判定。回放默认 50 Hz；关闭窗口、Ctrl+C 或 Python 异常退出时关闭文件并写回缓冲数据。Docker 将项目 `outputs/` 单独挂载为可写目录，CSV 路径放在该目录下。
- CSV 中 `front_width_m` 和 `rear_width_m` 记录前、后两对足端的实际水平左右间距，单位 m。足端位置减去机身位置后绕竖直方向去除当前航向，分别计算 FL−FR 和 RL−RR；保留符号以发现交叉足位。它们包含支撑和摆动阶段，表示即时足端间距，分析时去掉启动阶段并统计完整步态周期，不将每一帧都等于目标站距作为要求。

### 并行回放评测

训练、固定命令回放、手柄和并行评测均不再按 URDF 角度范围硬裁剪 PD 目标关节角；动作裁剪、URDF 物理限位和最终力矩裁剪保留。已移除原先的 `--no-joint-target-clip` 诊断开关，运行时无需添加。CSV 中 `q_raw_*`、`q_target_*`、`q_actual_*` 按 SDK 关节顺序记录计算目标、执行目标和实际角度，前两项现在相同；`joint_target_clipping` 保留为 `False`，回放结束输出为 `joint_target_clip=off`。已有 checkpoint 没有因此重新训练，回放时使用当前模型与控制链。

`play.py --evaluate` 按 checkpoint 保存的训练范围生成独立命令矩阵；不与手柄或单个固定命令参数混用。当前全行为模型默认 **384 个环境**：4 种步态 × 32 组命令 × 3 个初始状态。每种步态包括 0.6 m/s 基准、前进/后退/停止、双向侧移和转向、速度组合、六项行为参数各自的上下限，以及 8 组分层随机组合。组合采用各范围内部 10%～90%，上下限另行单项评测；这不是所有参数的笛卡尔积穷举。未训练的参数保留原值，占空比、roll 和辅助命令不会擅自扩展。

```bash
sudo --preserve-env=DISPLAY,XAUTHORITY bash docker/play.sh \
  --checkpoint outputs/go2_ppo/20261106_055048_789767/model_10000.pt \
  --evaluate --seconds 15
```

- 默认打开一个窗口显示全部环境，**Tab** 依次聚焦下一只机器人，**G** 切换同一命令/初始状态的下一种步态，**V** 切换全局视图；聚焦时右键拖动旋转、滚轮缩放，跟随高度固定。左上角显示当前环境的命令、状态、案例与重复编号。
- 只收集结果时添加 `--headless`；Docker 不映射 X11，不需要 DISPLAY/XAUTHORITY。可用 `--eval-repeats` 调整初始状态重复数、`--eval-random` 调整每种步态的组合案例数、`--eval-seed` 固定评测随机种子。环境数由矩阵大小自动计算，不影响训练配置。
- 重复 0 使用标准初始状态；其他重复加入随机 yaw（±π）、roll/pitch（±3°）、关节偏移（±0.03 rad）、高度（±1 cm）、机身 xy 速度和 yaw 角速度（各 ±0.05）及随机步态相位。同一重复编号在不同命令/步态间采用相同初始扰动，方便成对比较；完整初始状态记录在 manifest 中。
- 平地摩擦系数固定 1、恢复系数固定 0，命令全程不重采样。关闭回合超时和自动重置，每个环境仅统计到第一次失败（包含终止控制步），之后不再计入指标。边界命令单独标记，低机身高度、高抬腿等极端条件的失败与基准失败分开分析。
- 结果写入新的 `outputs/eval_model_10000_时间戳/`，也可用 `--eval-output outputs/指定新目录`。已有目录会拒绝覆盖。`manifest.json` 保存配置、命令矩阵和初始状态；`summary.csv` 每环境一行，分别记录全程与去掉前 2 秒后的跟踪、姿态、足间距、接触、奖励和饱和指标；`tracking.csv` 以 10 Hz 保存时序并额外保留终止帧。失败早于 2 秒的环境，其稳态指标为 NaN，失败状态仍保留；窗口提前关闭或 Ctrl+C 会保存部分结果并标记未完成。
- 航向误差扣除每只机器人的初始 yaw，再与命令 yaw rate 的时间积分比较；直线路径偏差只在零转向且有平移命令时计算，允许主动侧移。转弯的参考位置按平面恒定机身速度积分，属于运动学诊断；大俯仰/横滚时 Euler 航向变化率与机身 z 角速度并不相同，不能把两者差异直接视为控制失败。足端净空扣除足半径，足间距包含摆动期；力矩饱和统计使用每个控制步的最后一个物理子步，不冒充全物理频率统计。

## 参考资料与 50 系教程记录

- [论文：Walk These Ways](https://proceedings.mlr.press/v205/margolis23a/margolis23a.pdf)：方法与实验的主要依据，Go2 的机器人参数与论文 Go1 参数分别核对。
- [原始 WTW 仓库](https://github.com/Improbable-AI/walk-these-ways)：核对训练结构、相位、奖励与课程；基于 Isaac Gym，沿用 legged_gym / RSL-RL 的结构并扩展历史与适应模块，训练入口调用自身的 `ppo_cse` 实现。
- [Teddy-Liao Go2 版本](https://github.com/Teddy-Liao/walk-these-ways-go2)：核对模型和 SDK2 接入差异。
- [RSL-RL](https://github.com/leggedrobotics/rsl_rl)：主线与历史版本的 Python/API 要求不同，依赖版本由 M2 验证后固定。
- [NVIDIA Isaac Gym 状态说明](https://developer.nvidia.com/isaac-gym/download)：Preview 4 已停止官方支持。
- [Qonsunday G1 教程](https://github.com/Qonsunday/g1_RL_tutorial)：用于 50 系环境参考，以下两份原文保留在本地。

| 原文 | 本地文件 | Git blob SHA-1 |
| --- | --- | --- |
| 训练流程，16 页 | [宇树g1强化学习教程（一）训练流程.pdf](../resources/local/references/g1_RL_tutorial/宇树g1强化学习教程（一）训练流程.pdf) | `b10bb81a15ee1390882fb9806374aeb088886492` |
| Docker 搭建，11 页 | [宇树G1强化学习教程（二）docker搭建.pdf](../resources/local/references/g1_RL_tutorial/宇树G1强化学习教程（二）docker搭建.pdf) | `46f849f6554922ca822491a9d4b77303499506f7` |

下载固定在上游提交 `95837ab9ecb77a703b861e9739d74b02e6d2833d`，两份 Git blob 哈希已核对。PDF 被 `.gitignore` 排除，换电脑可从上游该提交获取。

作者自述使用 RTX 5060 Ti、Ubuntu 22.04；第 7、9 页截图展示约 13.6 万 steps/s、40,000 次迭代、约 39 亿步和 7 小时 42 分钟的 G1 训练记录。这是作者环境的训练证据，PDF 未同时展示 GPU PhysX/pipeline 启动日志，本项目仍需 M2 验收。

教程路线为 CUDA 12.8、Python 3.8、修改并编译 PyTorch 2.3.1、Isaac Gym Preview 4、RSL-RL v1.0.2 与 Unitree G1 环境。原文没有可直接构建的 Dockerfile；部分正文写 CUDA 12.2，而拉取命令使用 12.8，搭建时以核对后的实际版本为准。

原文修改 `pytorch/Dockerfile` 的架构变量，对其实际执行的 `python setup.py bdist_wheel` 路径不直接生效；构建时导出的变量和 `select_compute_arch.cmake` 补丁才需要验证。将所有未知架构映射到 12.0 的补丁要限于本次显卡与源码版本。真实 CUDA 运算、GPU PhysX 连续步进与训练采样分别验证并记录。
