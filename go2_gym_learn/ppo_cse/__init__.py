import csv
import os
import signal
import time
from pathlib import Path

import torch
from go2_gym import ENVIRONMENT_IMPLEMENTATION
from .ppo import PPOCSE
from .actor_critic import ActorCriticCSE
from .training_state import (
    atomic_save, capture_environment, capture_physics, config_state, cpu_copy,
    random_state, restore_environment, restore_random_state,
)

class Runner:
    def __init__(self, env, train_cfg, log_dir):
        self.env = env
        self.cfg = train_cfg
        self.device = env.device

        runner_cfg = train_cfg["runner"]
        self.num_steps_per_env = runner_cfg["num_steps_per_env"]
        self.log_interval = runner_cfg.get("log_interval", 10)
        self.save_interval = runner_cfg.get("save_interval", 100)

        self.actor_critic = ActorCriticCSE(
            num_obs_history=env.num_obs,
            num_privileged_obs=env.num_privileged_obs,
            num_actions=env.num_actions,
            **train_cfg["policy"],
        ).to(self.device)

        self.alg = PPOCSE(
            self.actor_critic,
            device=str(self.device),
            **train_cfg["algorithm"],
        )
        self.alg.init_storage(
            env.num_envs,
            self.num_steps_per_env,
            [env.num_obs],
            [env.num_privileged_obs],
            [env.num_actions],
        )

        self.iteration = 0
        self.log_dir = Path(log_dir)
        self.log_dir.mkdir(parents=True, exist_ok=True)
        self.root_run = self.log_dir
        self._has_rollout_state = False
        self._physics_state = capture_physics(self.env.env.env)

    def learn(self, num_learning_iterations):
        self._stop_requested = False
        previous_handlers = {}

        def request_stop(signum, frame):
            self._stop_requested = True
            print("Stopping after the current PPO update; saving resumable state.", flush=True)

        try:
            for signum in (signal.SIGINT, signal.SIGTERM):
                previous_handlers[signum] = signal.signal(signum, request_stop)
            self._learn_updates(num_learning_iterations)
        finally:
            for signum, handler in previous_handlers.items():
                signal.signal(signum, handler)

    def _learn_updates(self, num_learning_iterations):
        if not self._has_rollout_state:
            self.env.reset()
            # 仅从头训练时错开首次超时；完整续训保留原计时和历史。
            self.env.episode_length_buf = torch.randint_like(
                self.env.episode_length_buf,
                high=int(self.env.max_episode_length),
            )
            obs = self.env.get_observations()
            self._has_rollout_state = True
        else:
            # getter 会追加历史帧；恢复后直接使用已保存的最后一帧历史。
            obs = self.env.env.obs_history

        privileged_obs = self.env.get_privileged_observations()
        self.actor_critic.train()

        fields = [
            "iteration",
            "mean_step_reward",
            "episode_return",
            "episode_length",
            "completed_episodes",
            "value_loss",
            "actor_loss",
            "estimation_loss",
            "validation_loss",
            "action_std",
            "wall_time",
        ]

        metrics_path = self.log_dir / "metrics.csv"
        if metrics_path.exists() and metrics_path.stat().st_size:
            with metrics_path.open(newline="") as source:
                reader = csv.DictReader(source)
                previous_fields = reader.fieldnames
                rows = list(reader) if previous_fields != fields else None
            if rows is not None:
                if previous_fields is None or set(previous_fields) - set(fields):
                    raise ValueError("Unsupported metrics CSV schema")
                temporary = metrics_path.with_suffix(".tmp")
                with temporary.open("w", newline="") as target:
                    writer = csv.DictWriter(target, fieldnames=fields)
                    writer.writeheader()
                    writer.writerows(rows)
                os.replace(str(temporary), str(metrics_path))

        with metrics_path.open(
            "a", newline=""
        ) as log_file:
            writer = csv.DictWriter(log_file, fieldnames=fields)
            if log_file.tell() == 0:
                writer.writeheader()

            for _ in range(num_learning_iterations):
                reward_sum = torch.zeros((), device=self.device)
                completed = 0
                return_sum = 0.0
                length_sum = 0.0

                #采样期间，网格参数不变
                with torch.inference_mode():
                    for _ in range(self.num_steps_per_env):
                        actions = self.alg.act(obs, privileged_obs)

                        obs, privileged_obs, rewards, dones, infos = (
                            self.env.step(actions)
                        )

                        self.alg.process_env_step(
                            rewards, dones, infos
                        )
                        reward_sum.add_(rewards.mean())

                        if "episode" in infos:
                            count = infos["terminal_env_ids"].numel()
                            completed += count
                            return_sum += (
                                infos["episode"]["return"].item() * count
                            )
                            length_sum += (
                                infos["episode"]["length"].item() * count
                            )
                    self.alg.compute_returns(obs, privileged_obs)

                # 更新阶段开始， 网络参数在这里变化
                (
                    value_loss,
                    actor_loss,
                    estimation_loss,
                    validation_loss,
                ) = self.alg.update_with_estimation()
                self.iteration += 1

                mean_reward = (
                    reward_sum / self.num_steps_per_env
                ).item()

                writer.writerow({
                    "iteration": self.iteration,
                    "wall_time": time.time(),
                    "mean_step_reward": mean_reward,
                    "episode_return": (
                        return_sum / completed if completed else None
                    ),
                    "episode_length": (
                        length_sum / completed if completed else None
                    ),
                    "completed_episodes": completed,
                    "value_loss": value_loss,
                    "actor_loss": actor_loss,
                    "estimation_loss": estimation_loss,
                    "validation_loss": validation_loss,
                    "action_std": (
                        self.actor_critic.std.detach().mean().item()
                    ),
                })

                if self.iteration % self.log_interval == 0:
                    log_file.flush()
                    print(
                        f"iter={self.iteration} "
                        f"reward={mean_reward:.5f} "
                        f"value_loss={value_loss:.4f} "
                        f"actor_loss={actor_loss:.4f} "
                        f"estimation_loss={estimation_loss:.4f} "
                        f"completed_episodes={completed}",
                        flush=True,
                    )

                if self.iteration % self.save_interval == 0:
                    log_file.flush()
                    self.save()
                if self._stop_requested:
                    log_file.flush()
                    break

        self.save()

    def save(self):
        if not self._has_rollout_state or self.alg.storage is None or self.alg.storage.step != 0:
            raise RuntimeError("Save training state only after a completed PPO update")
        checkpoint = {
            "training_state_version": 1,
            "environment_implementation": ENVIRONMENT_IMPLEMENTATION,
            "policy_type": "cse",
            "gait_free": self.env.env.cfg.gait_free,
            "model_state_dict": self.actor_critic.state_dict(),
            "optimizer_state_dict": self.alg.optimizer.state_dict(),
            "adaptation_optimizer_state_dict": (
                self.alg.adaptation_module_optimizer.state_dict()
            ),
            "iteration": self.iteration,
            "wall_time": time.time(),
            "root_run": str(self.root_run),
            "train_cfg": self.cfg,
            "environment_config": config_state(self.env.env.env),
            "environment_state": capture_environment(self.env, self._physics_state),
            "random_state": random_state(),
            "rng_state": torch.get_rng_state(),
        }
        curricula = self.env.env.command_curricula
        if curricula:
            checkpoint["command_curricula"] = {
                name: curriculum.state_dict()
                for name, curriculum in curricula.items()
            }
        if torch.cuda.is_available():
            checkpoint["cuda_rng_state_all"] = (
                torch.cuda.get_rng_state_all()
            )

        path = self.log_dir / f"model_{self.iteration}.pt"
        atomic_save(cpu_copy(checkpoint), path)

    def load(self, path):
        checkpoint = torch.load(
            path,
            map_location="cpu",
            weights_only=False,
        )
        if checkpoint.get("environment_implementation") != ENVIRONMENT_IMPLEMENTATION:
            raise ValueError("Checkpoint environment implementation mismatch; start from scratch")

        if checkpoint.get("policy_type") != "cse":
            raise ValueError("Expected a CSE checkpoint")

        if bool(checkpoint.get("gait_free", False)) != self.env.env.cfg.gait_free:
            raise ValueError("Cannot resume across WTW and gait-free modes")

        if checkpoint["train_cfg"] != self.cfg:
            raise ValueError("Training configuration mismatch")
        full_state = "training_state_version" in checkpoint
        if full_state:
            if checkpoint["training_state_version"] != 1:
                raise ValueError("Unsupported training state version")
            if checkpoint["environment_config"] != config_state(self.env.env.env):
                raise ValueError("Full resume requires the same environment, controller and curriculum configuration")

        curricula = self.env.env.command_curricula
        saved_curricula = checkpoint.get("command_curricula", {})

        # 兼容早期只保存一套课程的 CSE 模型。
        if not saved_curricula and "command_curriculum" in checkpoint:
            saved_curricula = {
                "trot": checkpoint["command_curriculum"]
            }

        if set(curricula) != set(saved_curricula):
            raise ValueError("Curriculum categories mismatch")

        self.actor_critic.load_state_dict(
            checkpoint["model_state_dict"]
        )
        self.alg.optimizer.load_state_dict(
            checkpoint["optimizer_state_dict"]
        )
        self.alg.adaptation_module_optimizer.load_state_dict(
            checkpoint["adaptation_optimizer_state_dict"]
        )

        # PPO 使用自适应学习率，恢复优化器后也要同步这个变量。
        self.alg.learning_rate = (
            self.alg.optimizer.param_groups[0]["lr"]
        )

        for name, curriculum in curricula.items():
            curriculum.load_state_dict(saved_curricula[name])

        self.iteration = int(checkpoint["iteration"])
        self.root_run = Path(checkpoint.get("root_run", Path(path).resolve().parent))

        if full_state:
            restore_environment(self.env, checkpoint["environment_state"])
            self._physics_state = checkpoint["environment_state"]["base_properties"]
            self._has_rollout_state = True
            restore_random_state(checkpoint["random_state"])
        else:
            # 旧文件没有保存环境历史，不能补回当时未记录的状态。
            print("Legacy checkpoint: weights, optimizers and curriculum restored; environment history was not saved.", flush=True)
            torch.set_rng_state(checkpoint["rng_state"].cpu())
            if torch.cuda.is_available() and "cuda_rng_state_all" in checkpoint:
                torch.cuda.set_rng_state_all([value.cpu() for value in checkpoint["cuda_rng_state_all"]])

        # 新会话保留之前的曲线前缀，随后按全局 iteration 追加。
        previous_metrics = Path(path).resolve().parent / "metrics.csv"
        if previous_metrics.parent != self.log_dir.resolve() and previous_metrics.is_file():
            destination = self.log_dir / "metrics.csv"
            if destination.exists():
                raise ValueError("Resume destination already contains metrics")
            with previous_metrics.open(newline="") as source, destination.open("w", newline="") as target:
                reader = csv.DictReader(source)
                if reader.fieldnames is None:
                    raise ValueError("Resume source metrics has no CSV header")
                writer = csv.DictWriter(target, fieldnames=reader.fieldnames)
                writer.writeheader()
                writer.writerows(row for row in reader if int(row["iteration"]) <= self.iteration)
