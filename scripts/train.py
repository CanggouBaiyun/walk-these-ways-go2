import argparse
import json
import math
import random
import sys
from dataclasses import asdict
from datetime import datetime, timedelta, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "resources" / "local" / "references" / "rsl_rl"))

# Isaac Gym 必须先于 PyTorch 导入。
from go2_gym.envs.go2.go2_env import Go2Env
from go2_gym import ENVIRONMENT_IMPLEMENTATION

import torch
import numpy as np

from go2_gym.envs.go2.go2_config import Go2EnvConfig
from go2_gym_learn.env_adapter import RslRlEnv
from go2_gym.envs.wrappers.history_wrapper import HistoryWrapper
from go2_gym_learn.ppo_cse import Runner
from go2_gym_learn.ppo_cse.config import TRAIN_CFG


def main():
    parser = argparse.ArgumentParser(
        description="Train WTW with PD joint control, or an explicitly selected gait-free baseline"
    )
    parser.add_argument("--num-envs", type=int, default=4096)
    parser.add_argument("--iterations", type=int, default=20000,
                        help="number of additional PPO iterations, also when resuming")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--vx", type=float, default=0.3)
    parser.add_argument("--gait-free", action="store_true",
                        help="train the gait-free baseline instead of the default WTW policy")
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--resume", type=str, default=None,
                        help="resume a checkpoint using its saved configuration")
    source.add_argument("--config-from", type=Path, default=None,
                        help="start from scratch using an experiment config.json; do not load weights or curriculum progress")
    parser.add_argument("--control-type", choices=("P", "actuator_net"), default=None,
                        help="override the joint controller for a fresh training run")
    parser.add_argument("--lin-vel-x-range", type=float, nargs=2, default=None,
                        metavar=("LOW", "HIGH"), help="vx curriculum limits for a fresh run, in m/s")
    parser.add_argument("--ang-vel-yaw-range", type=float, nargs=2, default=None,
                        metavar=("LOW", "HIGH"), help="yaw-rate curriculum limits for a fresh run, in rad/s")
    args = parser.parse_args()

    if args.num_envs < 1 or args.iterations < 1:
        parser.error("num-envs and iterations must be positive")
    if args.gait_free and (args.resume is not None or args.config_from is not None):
        parser.error("With --resume/--config-from the saved configuration determines gait-free mode")
    for name in ("lin_vel_x_range", "ang_vel_yaw_range"):
        bounds = getattr(args, name)
        if bounds is not None:
            if args.resume is not None:
                parser.error("Cannot change curriculum limits when resuming; use --config-from for a fresh run")
            if not all(math.isfinite(value) for value in bounds) or bounds[0] >= bounds[1]:
                parser.error("{} requires finite LOW < HIGH".format(name))

    if args.resume is not None:
        resume_path = Path(args.resume).resolve()
        if not resume_path.is_file():
            parser.error("resume checkpoint does not exist: {}".format(resume_path))
        args.resume = str(resume_path)
        previous = json.loads(
            (resume_path.parent / "config.json").read_text(encoding="utf-8")
        )
        if previous.get("environment_implementation") != ENVIRONMENT_IMPLEMENTATION:
            parser.error("Checkpoint environment implementation mismatch")

        env_cfg = Go2EnvConfig(**previous["environment"])
        if args.control_type is not None and args.control_type != env_cfg.control_type:
            parser.error("Cannot change the controller when resuming; use --config-from for a fresh run")
        train_cfg = previous["training"]
        args.seed = previous["arguments"]["seed"]
        args.num_envs = env_cfg.num_envs
    elif args.config_from is not None:
        args.config_from = args.config_from.resolve()
        if not args.config_from.is_file():
            parser.error("experiment configuration does not exist: {}".format(args.config_from))
        previous = json.loads(args.config_from.read_text(encoding="utf-8"))
        if previous.get("environment_implementation") != ENVIRONMENT_IMPLEMENTATION:
            parser.error("Experiment environment implementation mismatch")
        env_cfg = Go2EnvConfig(**previous["environment"])
        env_cfg.num_envs = args.num_envs
        train_cfg = previous["training"]
        # Keep the old experiment's seed as well as its PPO/environment settings.
        args.seed = previous["arguments"]["seed"]
        args.config_from = str(args.config_from)
    else:
        env_cfg = Go2EnvConfig(num_envs=args.num_envs, gait_free=args.gait_free)
        if not env_cfg.gait_free:
            env_cfg.command_sampling = True
            env_cfg.command_curriculum = True
            env_cfg.gaitwise_curricula = True
            env_cfg.stance_width_sampling = True
            env_cfg.footswing_height_sampling = True
            env_cfg.behavior_command_sampling = True
        # Match the WTW run's dynamics, noise and initial-state randomization.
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

    if args.control_type is not None:
        env_cfg.control_type = args.control_type
    for name, column in (("lin_vel_x_range", 0), ("ang_vel_yaw_range", 2)):
        bounds = getattr(args, name)
        if bounds is not None:
            if not bounds[0] <= env_cfg.curriculum_initial_low[column] <= env_cfg.curriculum_initial_high[column] <= bounds[1]:
                parser.error("{} must contain the initial curriculum range".format(name))
            setattr(env_cfg, name, tuple(bounds))

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    random.seed(args.seed)
    run_name = datetime.now(timezone(timedelta(hours=8), "Asia/Shanghai")).strftime("%Y%m%d_%H%M%S_%f")
    experiment = "go2_gait_free" if env_cfg.gait_free else (
        "go2_ppo_pd" if env_cfg.control_type == "P" else "go2_ppo"
    )
    log_dir = ROOT / "outputs" / experiment / run_name
    log_dir.mkdir(parents=True, exist_ok=True)
    config_snapshot = {
        "environment_implementation": ENVIRONMENT_IMPLEMENTATION,
        "observation_mode": "history",
        "arguments": vars(args),
        "environment": asdict(env_cfg),
        "training": train_cfg,
    }
    (log_dir / "config.json").write_text(
        json.dumps(config_snapshot, indent=2), encoding="utf-8"
    )

    print(
        f"Training setup: mode={'gait_free' if env_cfg.gait_free else 'WTW'} "
        f"controller={env_cfg.control_type} kp={env_cfg.kp} kd={env_cfg.kd} "
        f"num_envs={env_cfg.num_envs} iterations={args.iterations} "
        f"gravity_randomization={env_cfg.randomize_gravity} "
        f"start={'resume' if args.resume else 'scratch'}",
        flush=True,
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
