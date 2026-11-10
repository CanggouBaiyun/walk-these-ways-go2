import math
import argparse
import json
import sys
from dataclasses import asdict
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "references" / "rsl_rl"))

# Isaac Gym 必须先于 PyTorch 导入。
from go2_gym.envs.go2.go2_env import Go2Env
from go2_gym import ENVIRONMENT_IMPLEMENTATION

import torch

from go2_gym.envs.go2.go2_config import (Go2EnvConfig, REFERENCE_JOINT_POSITIONS)
from go2_gym_learn.env_adapter import RslRlEnv
from go2_gym.envs.wrappers.history_wrapper import HistoryWrapper
from go2_gym_learn.ppo_cse import Runner
from go2_gym_learn.ppo_cse.config import TRAIN_CFG

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--num-envs", type=int, default=4096)
    parser.add_argument("--iterations", type=int, default=100000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--vx", type=float, default=0.3)
    parser.add_argument("--sample-commands", action="store_true")
    parser.add_argument("--curriculum", action="store_true")
    parser.add_argument("--gaitwise-curricula", action="store_true")
    parser.add_argument("--raibert-y-weight", type=float, default=None)
    parser.add_argument("--sample-stance-width", action="store_true")
    parser.add_argument("--sample-footswing-height", action="store_true")
    parser.add_argument("--sample-behaviors", action="store_true")
    parser.add_argument("--stance-width-range", type=float, nargs=2, default=None)
    parser.add_argument("--reference-pose", action="store_true")
    parser.add_argument("--resume", type=str, default=None, help="resume a checkpoint using its saved configuration")
    args = parser.parse_args()

    if args.reference_pose and args.resume is not None:
        parser.error(
            "Start reference-pose training from scratch; "
            "resume its checkpoints without this flag"
        )

    if args.num_envs < 1 or args.iterations < 1:
        parser.error("num-envs and iterations must be positive")

    if args.resume is not None:
        resume_path = Path(args.resume).resolve()
        if not resume_path.is_file():
            parser.error("resume checkpoint does not exist: {}".format(resume_path))
        args.resume = str(resume_path)

        previous = json.loads(
            (resume_path.parent / "config.json").read_text(
                encoding="utf-8"
            )
        )
        if previous.get("environment_implementation") != ENVIRONMENT_IMPLEMENTATION:
            parser.error("Checkpoint uses the old SDK-order environment; start a new run without --resume")

        env_cfg = Go2EnvConfig(**previous["environment"])
        train_cfg = previous["training"]

        args.seed = previous["arguments"]["seed"]
        args.num_envs = env_cfg.num_envs
    else:
        env_cfg = Go2EnvConfig(num_envs=args.num_envs)
        # 标准训练直接使用两版共有的完整配置，旧开关仍可随命令传入。
        env_cfg.gaitwise_curricula = True
        env_cfg.command_curriculum = True
        env_cfg.command_sampling = True
        env_cfg.behavior_command_sampling = True
        env_cfg.stance_width_sampling = True
        env_cfg.footswing_height_sampling = True
        env_cfg.randomize_contact_materials = True
        env_cfg.randomize_base_mass = True
        env_cfg.randomize_motor_strength = True
        env_cfg.randomize_motor_offset = True
        env_cfg.randomize_gravity = True
        env_cfg.add_noise = True
        env_cfg.randomize_initial_state = True

        commands = list(env_cfg.default_commands)
        commands[0] = args.vx
        env_cfg.default_commands = tuple(commands)

        train_cfg = TRAIN_CFG

    if args.sample_stance_width:
        env_cfg.stance_width_sampling = True
        env_cfg.command_sampling = True
    if args.raibert_y_weight is not None:
        if(not math.isfinite(args.raibert_y_weight) or args.raibert_y_weight <= 0.0):
            parser.error("raibert-y-weight must be positive and finite")
        env_cfg.raibert_y_weight = args.raibert_y_weight
    if args.stance_width_range is not None:
        low, high = args.stance_width_range
        if not (
            math.isfinite(low) and math.isfinite(high) and 0.0 < low < high
        ):
            parser.error("stance-width-range requires 0 < low < high")

        env_cfg.stance_width_range = (low, high)
        env_cfg.stance_width_sampling = True
        env_cfg.command_sampling = True

    if args.sample_footswing_height:
        env_cfg.footswing_height_sampling = True
        env_cfg.command_sampling = True

    if args.sample_behaviors:
        env_cfg.command_sampling = True
        env_cfg.behavior_command_sampling = True

        env_cfg.stance_width_sampling = True
        env_cfg.stance_width_range = (0.10, 0.45)

        env_cfg.footswing_height_sampling = True
        env_cfg.footswing_height_range = (0.03, 0.35)

        env_cfg.gait_frequency_range = (2.0, 4.0)

        # 高度命令最低对应 0.30 - 0.25 = 0.05 m。
        env_cfg.termination_height = 0.05
    if args.reference_pose:
        env_cfg.default_joint_positions = REFERENCE_JOINT_POSITIONS
    torch.manual_seed(args.seed)

    run_name = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    log_dir = ROOT / "outputs" / "go2_ppo" / run_name
    log_dir.mkdir(parents=True, exist_ok=True)

    config_snapshot = {
        "environment_implementation": ENVIRONMENT_IMPLEMENTATION,
        "observation_mode": "history",
        "arguments": vars(args),
        "environment": asdict(env_cfg),
        "training": train_cfg,
    }
    (log_dir / "config.json").write_text(
        json.dumps(config_snapshot, indent=2),
        encoding="utf-8",
    )

    env = Go2Env(env_cfg, headless=True)
    try:
        history_env = HistoryWrapper(env)
        runner = Runner(RslRlEnv(history_env), train_cfg, log_dir)
        if args.resume is not None:
            runner.load(args.resume)
            print(
                f"Resumed iteration={runner.iteration}; "
                f"target_iteration={runner.iteration + args.iterations}",
                flush=True,
            )
        print(f"Training output: {log_dir}", flush=True)
        runner.learn(args.iterations)

    finally:
        env.close()


if __name__ == "__main__":
    main()
