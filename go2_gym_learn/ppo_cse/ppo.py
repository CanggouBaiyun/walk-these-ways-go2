import torch
from torch import nn
from torch.nn import functional as F

from rsl_rl.algorithms import PPO as RslPPO
from .actor_critic import ActorCriticCSE

class PPOCSE(RslPPO):
    def __init__(
        self,
        actor_critic: ActorCriticCSE,
        adaptation_module_learning_rate=1e-3,
        **ppo_kwargs,
    ):
        super().__init__(actor_critic, **ppo_kwargs)
        self.cse_actor_critic = actor_critic

        self.adaptation_module_optimizer = torch.optim.Adam(
            actor_critic.parameters(),
            lr=adaptation_module_learning_rate,
        )

    def act(self, obs, critic_obs):
        obs_history, privileged_obs = obs, critic_obs
        # Actor 使用历史和自己估计的参数。
        self.transition.actions = (
            self.actor_critic.act(obs_history).detach()
        )

        # Critic 使用历史和仿真真实参数。
        self.transition.values = self.cse_actor_critic.evaluate(
            obs_history, privileged_obs
        ).detach()

        self.transition.actions_log_prob = (
            self.actor_critic.get_actions_log_prob(
                self.transition.actions
            ).detach()
        )
        self.transition.action_mean = (
            self.actor_critic.action_mean.detach()
        )
        self.transition.action_sigma = (
            self.actor_critic.action_std.detach()
        )

        # 分别保存2100D历史和2D真实标签。
        self.transition.observations = obs_history
        self.transition.critic_observations = privileged_obs

        return self.transition.actions

    @torch.no_grad()
    def compute_returns(self, last_critic_obs, privileged_obs=None):
        if self.storage is None:
            raise RuntimeError("Call init_storage before computing returns")
        last_values = self.cse_actor_critic.evaluate(
            last_critic_obs, privileged_obs
        )
        self.storage.compute_returns(
            last_values, self.gamma, self.lam
        )

    @torch.no_grad()
    def _update_learning_rate(self, old_mean, old_std):
        if self.desired_kl is None or self.schedule != "adaptive":
            return

        mean = self.actor_critic.action_mean
        std = self.actor_critic.action_std

        kl = (
            torch.log(std / old_std + 1e-5)
            + (
                old_std.square()
                + (old_mean - mean).square()
            ) / (2.0 * std.square())
            - 0.5
        ).sum(dim=-1).mean()

        if kl > 2.0 * self.desired_kl:
            self.learning_rate = max(
                1e-5, self.learning_rate / 1.5
            )
        elif 0.0 < kl < 0.5 * self.desired_kl:
            self.learning_rate = min(
                1e-2, self.learning_rate * 1.5
            )

        for group in self.optimizer.param_groups:
            group["lr"] = self.learning_rate

    def _update_estimator(self, obs_history, privileged_obs):
        prediction = self.cse_actor_critic.estimate_privileged(
            obs_history
        )

        # 约80%用于监督更新，剩余用于观察误差。
        split = (obs_history.shape[0] // 5) * 4
        if split == 0:
            raise ValueError(
                "CSE requires at least 5 samples per mini-batch"
            )

        estimation_loss = F.mse_loss(
            prediction[:split],
            privileged_obs[:split],
        )

        with torch.no_grad():
            validation_loss = F.mse_loss(
                prediction[split:],
                privileged_obs[split:],
            )

        self.adaptation_module_optimizer.zero_grad()
        estimation_loss.backward()
        self.adaptation_module_optimizer.step()

        return estimation_loss.item(), validation_loss.item()

    def update(self):
        # 保持 RSL-RL 的两个 PPO 损失返回值；CSE Runner 另取估计损失。
        value_loss, actor_loss, _, _ = self.update_with_estimation()
        return value_loss, actor_loss

    def update_with_estimation(self):
        if self.storage is None:
            raise RuntimeError("Call init_storage before updating PPO")
        loss_sums = [0.0, 0.0, 0.0, 0.0]
        num_updates = 0

        batches = self.storage.mini_batch_generator(
            self.num_mini_batches,
            self.num_learning_epochs,
        )

        for batch in batches:
            (
                history,
                privileged,
                actions,
                old_values,
                advantages,
                returns,
                old_log_prob,
                old_mean,
                old_std,
                _,
                _,
            ) = batch

            # 用当前网络重新计算已采样动作的概率和状态价值。
            self.actor_critic.act(history)
            log_prob = self.actor_critic.get_actions_log_prob(
                actions
            )
            values = self.cse_actor_critic.evaluate(
                history, privileged
            )
            entropy = self.actor_critic.entropy.mean()

            self._update_learning_rate(old_mean, old_std)

            # PPO策略损失。
            ratio = torch.exp(
                log_prob - old_log_prob.squeeze(-1)
            )
            advantage = advantages.squeeze(-1)

            surrogate = -advantage * ratio
            surrogate_clipped = -advantage * ratio.clamp(
                1.0 - self.clip_param,
                1.0 + self.clip_param,
            )
            actor_loss = torch.maximum(
                surrogate, surrogate_clipped
            ).mean()

            # Critic价值损失。
            value_error = (values - returns).square()

            if self.use_clipped_value_loss:
                clipped_values = old_values + (
                    values - old_values
                ).clamp(-self.clip_param, self.clip_param)

                clipped_error = (
                    clipped_values - returns
                ).square()

                value_loss = torch.maximum(
                    value_error, clipped_error
                ).mean()
            else:
                value_loss = value_error.mean()

            ppo_loss = (
                actor_loss
                + self.value_loss_coef * value_loss
                - self.entropy_coef * entropy
            )

            self.optimizer.zero_grad()
            ppo_loss.backward()
            nn.utils.clip_grad_norm_(
                self.actor_critic.parameters(),
                self.max_grad_norm,
            )
            self.optimizer.step()

            # PPO更新后，再执行一次估计器监督更新
            estimation_loss, validation_loss = (
                self._update_estimator(history, privileged)
            )

            loss_sums[0] += value_loss.item()
            loss_sums[1] += actor_loss.item()
            loss_sums[2] += estimation_loss
            loss_sums[3] += validation_loss
            num_updates += 1

        self.storage.clear()

        return (
            loss_sums[0] / num_updates,
            loss_sums[1] / num_updates,
            loss_sums[2] / num_updates,
            loss_sums[3] / num_updates,
        )
