# Walk These Ways on Go2

在宇树 Go2 平台上独立复现 [Walk These Ways: Tuning Robot Control for Generalization with Multiplicity of Behavior](https://proceedings.mlr.press/v205/margolis23a/margolis23a.pdf)。目标是训练能够跟踪速度指令，并通过步态、频率、机身姿态和抬脚高度等参数调节行为的四足控制策略。

项目处于开发初期，当前提供 Go2 模型及关节与执行器映射检查。目录职责与 Go2 参考项目对应：

```text
go2_gym/          仿真环境、机器人配置和奖励
go2_gym_learn/    PPO、策略网络与训练扩展
go2_gym_deploy/   策略推理与 SDK2 部署
scripts/         检查、训练与回放入口
resources/       机器人模型、来源记录和许可证
```

训练与部署目录目前仅建立包入口，具体功能将逐步实现。

## 模型检查

在安装了 MuJoCo 的环境中，从项目根目录执行：

```bash
python -m scripts.test
```

也可在独立 Python 环境中通过 `pip install -e '.[model-check]'` 安装项目和模型检查依赖。检查使用项目内的 Go2 MJCF，输出 SDK2 关节顺序与仿真索引，成功时显示 `PASS`；当前入口只检查模型和映射。

Go2 模型来自 Unitree，版本及文件校验值见 [SOURCE.json](resources/robots/go2/SOURCE.json)，许可证见 [LICENSE](resources/robots/go2/LICENSE)。

详细计划、学习安排和工作记录见 [REPRODUCTION.md](REPRODUCTION.md)。

## 参考项目

- [Improbable-AI/walk-these-ways](https://github.com/Improbable-AI/walk-these-ways)
- [Teddy-Liao/walk-these-ways-go2](https://github.com/Teddy-Liao/walk-these-ways-go2)
