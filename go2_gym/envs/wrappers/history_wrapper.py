import torch

class HistoryWrapper:
    def __init__(self, env):
        self.env = env
        self.num_obs = env.num_obs
        self.history_length = env.cfg.num_observation_history
        self.num_obs_history = self.num_obs * self.history_length

        self.obs_history = torch.zeros(
            env.num_envs,
            self.num_obs_history,
            dtype=torch.float32,
            device=env.device,
        )

    def __getattr__(self, name):
        # 没有在包装器中定义的属性，交给底层环境
        return getattr(self.env, name)

    def _pack_observations(self, obs, privileged_obs):
        return {
            "obs": obs,
            "privileged_obs": privileged_obs,
            "obs_history": self.obs_history,
        }

    @torch.no_grad()
    def reset(self, env_ids=None):
        obs = self.env.reset(env_ids)

        # 对齐参考包装器：显式重置清空历史，由 getter 追加初始帧。
        if env_ids is None:
            self.obs_history.zero_()
        else:
            self.obs_history[env_ids] = 0.0

        return self._pack_observations(
            obs, self.env.get_privileged_observations()
        )

    @torch.no_grad()
    def step(self, actions):
        obs, privileged_obs, rewards, dones, infos = (
            self.env.step(actions)
        )
        privileged_obs = self.env.get_privileged_observations()

        # 删除最旧的一帧，追加当前这一帧
        self.obs_history = torch.cat(
            (
                self.obs_history[:, self.num_obs:],
                obs,
            ),
            dim=-1,
        )

        observations = self._pack_observations(
            obs, privileged_obs
        )
        return observations, rewards, dones, infos

    @torch.no_grad()
    def get_observations(self):
        obs = self.env.get_observations()
        privileged_obs = self.env.get_privileged_observations()
        self.obs_history = torch.cat(
            (self.obs_history[:, self.num_obs:], obs), dim=-1,
        )
        return self._pack_observations(obs, privileged_obs)
