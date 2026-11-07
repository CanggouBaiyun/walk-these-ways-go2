class RslRlEnv:
    """Expose Go2Env through the RSL-RL v1.0.2 interface."""

    def __init__(self, env):
        self.env = env
        self.num_envs = env.num_envs
        self.use_history = hasattr(env, "num_obs_history")
        self.num_obs = (
            env.num_obs_history if self.use_history else env.num_obs
        )
        self.num_actions = env.num_actions
        self.num_privileged_obs = (
            env.num_privileged_obs if self.use_history else None
        )
        self.max_episode_length = env.max_episode_steps
        self.device = env.device

    @property
    def episode_length_buf(self):
        return self.env.episode_steps


    @episode_length_buf.setter
    def episode_length_buf(self, value):
        self.env.episode_steps.copy_(value)

    def get_observations(self):
        obs = self.env.get_observations()
        return obs["obs_history"] if self.use_history else obs

    def get_privileged_observations(self):
        if self.use_history:
            return self.env.get_privileged_observations()
        return None

    def reset(self, env_ids=None):
        observations = self.env.reset(env_ids)

        if self.use_history:
            return (
                observations["obs_history"],
                observations["privileged_obs"],
            )

        return observations, None


    def step(self, actions):
        if self.use_history:
            observations, rewards, dones, infos = self.env.step(actions)
            return (
                observations["obs_history"],
                observations["privileged_obs"],
                rewards,
                dones,
                infos,
            )

        return self.env.step(actions)

    def close(self):
        self.env.close()
