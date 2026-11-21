import math

from go2_gym.envs.go2.go2_env import Go2Env
from go2_gym.envs.go2.go2_config import Go2EnvConfig

import torch


def main():
    cfg = Go2EnvConfig(num_envs=128)
    env = Go2Env(cfg, headless=True)
    try:
        actions = torch.zeros_like(env.actions)
        num_steps = round(22.0 / cfg.policy_dt)
        completed_episodes = 0
        reward_sum = torch.zeros((), device=env.device)
        obs = env.get_observations()
        # 策略动作已采用模型顺序，用名称定位右前大腿。
        fr_thigh = env.dof_names.index("FR_thigh_joint")
        for step in range(num_steps):
            actions.zero_()
            if 3.0 <= step * cfg.policy_dt < 6.0:
                actions[0, fr_thigh] = 0.2
            obs, _, rewards, _, infos = env.step(actions)
            reward_sum.add_(rewards.sum())
            completed_episodes += infos["terminal_env_ids"].numel()

        assert tuple(obs.shape) == (env.num_envs, 70)
        assert obs.device == env.device and torch.isfinite(obs).all().item()
        before = (env.physics_steps, env.action_updates)
        assert torch.equal(obs, env.get_observations())
        assert torch.equal(obs, env.get_observations())
        assert before == (env.physics_steps, env.action_updates)

        # 上游全量 reset 会执行一个零动作控制步。
        reset_obs = env.reset()
        assert tuple(reset_obs.shape) == (env.num_envs, 70)
        assert env.physics_steps == before[0] + cfg.decimation
        assert env.action_updates == before[1] + 1
        assert torch.all(env.episode_steps == 1).item()
        assert torch.count_nonzero(reset_obs[:, 42:66]).item() == 0
        assert torch.all(
            (env.root_states[:, 2] > 0.25) & (env.root_states[:, 2] < 0.40)
        ).item()

        # 局部 reset 不推进物理；执行器/目标历史与当前动作按上游保留。
        carried_names = (
            "target", "torques", "actions", "previous_target",
            "previous_previous_target", "joint_pos_err_last",
            "joint_pos_err_last_last", "joint_vel_last", "joint_vel_last_last",
            "previous_contacts",
        )
        carried = {name: getattr(env, name).clone() for name in carried_names}
        roots = env.root_states.clone()
        joints = env.dof_state.clone()
        before = (env.physics_steps, env.action_updates)
        env.reset([1])
        for name, values in carried.items():
            assert torch.equal(getattr(env, name), values), name
        assert torch.equal(env.root_states[2:], roots[2:])
        assert torch.equal(env.dof_state[2:], joints[2:])
        assert before == (env.physics_steps, env.action_updates)
        assert env.episode_steps[1].item() == 0
        assert env.gait_phase[1].item() == 0
        assert not env.previous_actions[1].any().item()
        assert all(not delayed[1].any().item() for delayed in env.lag_buffer)

        # 关闭自动重置后检查超时与身体触地可同时成立。
        env.auto_reset = False
        env.episode_steps.fill_(env.max_episode_steps)
        _, _, _, _, infos = env.step(torch.zeros_like(actions))
        assert infos["time_outs"].all().item()
        saved_height = env.root_states[:, 2].clone()
        try:
            env.root_states[:, 2] = env.env_origins[:, 2] + cfg.termination_height - 0.01
            terminated, truncated = env.get_termination_flags()
            assert terminated.all().item() and truncated.all().item()
        finally:
            env.root_states[:, 2] = saved_height

        # 诊断速度仍按机身坐标计算，SDK 映射仅用于硬件/日志。
        saved_root = env.root_states[0].clone()
        try:
            half_sqrt = math.sqrt(0.5)
            env.root_states[0, 3:7] = env.root_states.new_tensor(
                [0.0, 0.0, half_sqrt, half_sqrt]
            )
            env.root_states[0, 7:10] = env.root_states.new_tensor([1.0, 0.0, 0.0])
            linear, _ = env._get_base_velocities()
            assert torch.allclose(
                linear[0], linear.new_tensor([0.0, -1.0, 0.0]), atol=1e-6
            )
        finally:
            env.root_states[0].copy_(saved_root)

        mean_reward = (reward_sum / (num_steps * env.num_envs)).item()
        print(
            f"PASS: Go2 environment ({env.num_envs} envs), "
            f"completed_episodes={completed_episodes}, "
            f"mean_step_reward={mean_reward:.5f}",
            flush=True,
        )
    finally:
        env.close()


if __name__ == "__main__":
    main()
