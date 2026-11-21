import torch
from torch import nn

from rsl_rl.modules import ActorCritic as RslActorCritic
from rsl_rl.modules.actor_critic import get_activation

class ActorCriticCSE(RslActorCritic):
    def __init__(
        self,
        num_obs_history,
        num_privileged_obs,
        num_actions,
        adaptation_hidden_dims=(256, 128),
        activation="elu",
        **policy_kwargs,
    ):
        # Actor 使用历史 + 估计参数。
        # Critic 使用历史 + 真实参数，输入维度相同
        input_dim = num_obs_history + num_privileged_obs

        layers = []
        previous_dim = num_obs_history

        for hidden_dim in adaptation_hidden_dims:
            layers.append(nn.Linear(previous_dim, hidden_dim))
            layers.append(get_activation(activation))
            previous_dim = hidden_dim

        layers.append(
            nn.Linear(previous_dim, num_privileged_obs)
        )
        # 上游先初始化估计器，再初始化 Actor/Critic；保持同一抽样顺序。
        adaptation_module = nn.Sequential(*layers)
        super().__init__(
            num_actor_obs=input_dim,
            num_critic_obs=input_dim,
            num_actions=num_actions,
            activation=activation,
            **policy_kwargs,
        )
        self.num_obs_history = num_obs_history
        self.num_privileged_obs = num_privileged_obs
        self.adaptation_module = adaptation_module

    def estimate_privileged(self, obs_history):
        return self.adaptation_module(obs_history)

    def _get_actor_input(self, obs_history):
        estimated = self.estimate_privileged(obs_history)
        return torch.cat((obs_history, estimated), dim=-1)

    def update_distribution(self, observations):
        actor_input = self._get_actor_input(observations)
        super().update_distribution(actor_input)

    def act_inference(self, observations):
        actor_input = self._get_actor_input(observations)
        return super().act_inference(actor_input)

    def act_with_privileged(self, observations, privileged_obs):
        """Diagnostic inference with true domain parameters; weights stay fixed."""
        actor_input = torch.cat((observations, privileged_obs), dim=-1)
        return super().act_inference(actor_input)

    def evaluate(self, critic_observations, privileged_obs=None, **kwargs):
        # 同时支持父类的已拼接输入，以及 CSE 的历史 + 特权观测。
        critic_input = critic_observations
        if privileged_obs is not None:
            critic_input = torch.cat(
                (critic_observations, privileged_obs), dim=-1
            )
        return super().evaluate(critic_input, **kwargs)
