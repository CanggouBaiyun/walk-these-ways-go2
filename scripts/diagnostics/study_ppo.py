"""M1: trace an official RSL-RL PPO rollout and update on a tiny control task."""

import argparse
import hashlib
import json
import math
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[2]


def load_rsl_source() -> None:
    """Use the same, unmodified source revision that was read in the lessons."""
    directory = ROOT / "resources/local/references/rsl_rl"
    manifest = json.loads((ROOT / "docs/references/rsl_rl_source.json").read_text())
    for name, expected in manifest["sha256"].items():
        path = directory / name
        if not path.is_file():
            raise RuntimeError(f"Missing RSL-RL source: {path}. See the M1 section in docs/reproduction.md.")
        if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
            raise RuntimeError(f"RSL-RL source differs from the study revision: {path}")
    sys.path.insert(0, str(directory))
    print(f"RSL-RL: {manifest['tag']} @ {manifest['commit']}", flush=True)
    print(f"Source: {directory}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--iterations", type=int, default=1)
    args = parser.parse_args()
    if args.iterations < 1:
        parser.error("--iterations must be positive")
    load_rsl_source()

    import torch
    from rsl_rl.algorithms import PPO
    from rsl_rl.modules import ActorCritic

    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")
    torch.manual_seed(42)

    class VelocityEnv:
        """Four independent scalars: acceleration controls velocity toward a command."""

        num_envs = 4
        num_obs = 2
        num_privileged_obs = None
        num_actions = 1

        def __init__(self):
            self.command = torch.linspace(-1.0, 1.0, self.num_envs, device=device)
            self.velocity = torch.zeros(self.num_envs, device=device)

        def get_observations(self):
            # Allocate a fresh tensor: env.step must not overwrite the old
            # observation temporarily held by PPO.transition before storage.copy_.
            return torch.stack((self.velocity, self.command), dim=-1)

        def get_privileged_observations(self):
            return None

        def reset(self):
            self.velocity.zero_()
            return self.get_observations(), None

        def step(self, actions):
            acceleration = actions[:, 0].clamp(-1.0, 1.0)
            self.velocity = self.velocity + 0.05 * acceleration
            reward = -(self.velocity - self.command).square() - 0.01 * acceleration.square()
            # This continuing task has no episode boundary. A rollout still
            # ends after eight steps, and PPO bootstraps from the final state.
            dones = torch.zeros(self.num_envs, dtype=torch.bool, device=device)
            return self.get_observations(), None, reward, dones, {}

    env = VelocityEnv()
    steps = 8
    epochs = 2
    mini_batches = 2
    policy = ActorCritic(
        env.num_obs, env.num_obs, env.num_actions,
        actor_hidden_dims=[16, 16], critic_hidden_dims=[16, 16], init_noise_std=0.5,
    ).to(device)
    algorithm = PPO(
        policy, num_learning_epochs=epochs, num_mini_batches=mini_batches,
        clip_param=0.2, gamma=0.99, lam=0.95, learning_rate=1e-3,
        value_loss_coef=1.0, entropy_coef=0.01, use_clipped_value_loss=True,
        device=str(device),
    )
    algorithm.init_storage(
        env.num_envs, steps, [env.num_obs], [env.num_privileged_obs], [env.num_actions],
    )
    assert algorithm.storage is not None
    obs, _ = env.reset()
    actor_parameter = next(policy.actor.parameters())
    print(f"PyTorch={torch.__version__}, device={device}", flush=True)
    print(f"N={env.num_envs}, T={steps}, observations=2, actions=1", flush=True)
    print(f"samples={env.num_envs * steps}, mini_batch_size={env.num_envs * steps // mini_batches}, "
          f"epochs={epochs}, mini_batches={mini_batches}", flush=True)

    def optimizer_steps():
        value = algorithm.optimizer.state.get(actor_parameter, {}).get("step", 0)
        return int(value.item()) if isinstance(value, torch.Tensor) else int(value)

    for iteration in range(args.iterations):
        print(f"\n=== iteration {iteration} ===", flush=True)
        previous_weights = actor_parameter.detach().clone()
        previous_steps = optimizer_steps()
        with torch.inference_mode():
            for step in range(steps):
                actions = algorithm.act(obs, obs)
                assert actions is not None
                next_obs, _, rewards, dones, infos = env.step(actions)
                algorithm.process_env_step(rewards, dones, infos)
                print(f"step={step}: obs={tuple(obs.shape)}, actions={tuple(actions.shape)}, "
                      f"rewards={tuple(rewards.shape)}, storage.step={algorithm.storage.step}", flush=True)
                if step == 0:
                    print("  observations [velocity, command]:", obs.cpu().tolist(), flush=True)
                    print("  sampled actions:", actions[:, 0].cpu().tolist(), flush=True)
                    print("  rewards:", rewards.cpu().tolist(), flush=True)
                obs = next_obs
            algorithm.compute_returns(obs)

        storage = algorithm.storage
        assert storage.step == steps
        assert tuple(storage.observations.shape) == (steps, env.num_envs, env.num_obs)
        assert tuple(storage.actions.shape) == (steps, env.num_envs, env.num_actions)
        print("storage.observations:", tuple(storage.observations.shape), flush=True)
        print("storage.actions:", tuple(storage.actions.shape), flush=True)
        print("storage.returns:", tuple(storage.returns.shape), flush=True)
        print("first-step old values:", storage.values[0, :, 0].cpu().tolist(), flush=True)
        print("first-step return targets:", storage.returns[0, :, 0].cpu().tolist(), flush=True)
        print("first-step raw GAE:", (storage.returns - storage.values)[0, :, 0].cpu().tolist(), flush=True)
        print(f"normalized advantages: mean={storage.advantages.mean().item():.6f}, "
              f"std={storage.advantages.std().item():.6f}", flush=True)

        value_loss, actor_loss = algorithm.update()
        updates = optimizer_steps() - previous_steps
        weight_change = (actor_parameter.detach() - previous_weights).norm().item()
        assert updates == epochs * mini_batches, updates
        assert storage.step == 0, "Storage cursor was not reset after update"
        assert math.isfinite(value_loss) and math.isfinite(actor_loss)
        assert weight_change > 0 and math.isfinite(weight_change), "Actor weights did not change"
        assert all(torch.isfinite(parameter).all().item() for parameter in policy.parameters())
        assert (policy.std > 0).all().item()
        print(f"value_loss={value_loss:.6f}, actor_loss={actor_loss:.6f}", flush=True)
        print(f"optimizer steps in this update={updates}; actor weight change norm={weight_change:.6f}",
              flush=True)
        print("action std:", policy.std.detach().cpu().tolist(), flush=True)
        print(f"storage.step after update={storage.step}", flush=True)

    print("PASS: M1 PPO rollout, GAE and parameter update traced", flush=True)


if __name__ == "__main__":
    main()
