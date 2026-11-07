"""Public PPO types for RSL-RL v1.0.2 (2ad79cf); no runtime replacement."""

from typing import Any, Dict, Optional, Sequence, Tuple
from torch import Tensor
from torch.optim import Adam
from rsl_rl.modules import ActorCritic
from rsl_rl.storage import RolloutStorage

class PPO:
    actor_critic: ActorCritic
    storage: Optional[RolloutStorage]
    transition: RolloutStorage.Transition
    optimizer: Adam
    device: str
    desired_kl: Optional[float]
    schedule: str
    learning_rate: float
    clip_param: float
    num_learning_epochs: int
    num_mini_batches: int
    value_loss_coef: float
    entropy_coef: float
    gamma: float
    lam: float
    max_grad_norm: float
    use_clipped_value_loss: bool
    def __init__(self, actor_critic: ActorCritic, num_learning_epochs: int = ...,
                 num_mini_batches: int = ..., clip_param: float = ...,
                 gamma: float = ..., lam: float = ..., value_loss_coef: float = ...,
                 entropy_coef: float = ..., learning_rate: float = ...,
                 max_grad_norm: float = ..., use_clipped_value_loss: bool = ...,
                 schedule: str = ..., desired_kl: Optional[float] = ...,
                 device: str = ...) -> None: ...
    def init_storage(self, num_envs: int, num_transitions_per_env: int,
                     actor_obs_shape: Sequence[int], critic_obs_shape: Sequence[Optional[int]],
                     action_shape: Sequence[int]) -> None: ...
    def act(self, obs: Tensor, critic_obs: Tensor) -> Tensor: ...
    def process_env_step(self, rewards: Tensor, dones: Tensor, infos: Dict[str, Any]) -> None: ...
    def compute_returns(self, last_critic_obs: Tensor) -> None: ...
    def update(self) -> Tuple[float, float]: ...
    def test_mode(self) -> None: ...
    def train_mode(self) -> None: ...
