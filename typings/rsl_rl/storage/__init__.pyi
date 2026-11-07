"""Type declarations for the pinned RSL-RL v1.0.2 rollout buffer.

Transition fields start empty and are populated during collection. These
declarations describe that lifecycle without modifying the dependency.
"""

from typing import Any, Iterator, Optional, Sequence, Tuple
from torch import Tensor

class RolloutStorage:
    class Transition:
        observations: Optional[Tensor]
        critic_observations: Optional[Tensor]
        actions: Optional[Tensor]
        rewards: Optional[Tensor]
        dones: Optional[Tensor]
        values: Optional[Tensor]
        actions_log_prob: Optional[Tensor]
        action_mean: Optional[Tensor]
        action_sigma: Optional[Tensor]
        hidden_states: Any
        def __init__(self) -> None: ...
        def clear(self) -> None: ...

    observations: Tensor
    privileged_observations: Optional[Tensor]
    actions: Tensor
    rewards: Tensor
    dones: Tensor
    actions_log_prob: Tensor
    values: Tensor
    returns: Tensor
    advantages: Tensor
    mu: Tensor
    sigma: Tensor
    step: int
    def __init__(self, num_envs: int, num_transitions_per_env: int,
                 obs_shape: Sequence[int], privileged_obs_shape: Sequence[Optional[int]],
                 actions_shape: Sequence[int], device: str = ...) -> None: ...
    def add_transitions(self, transition: Transition) -> None: ...
    def compute_returns(self, last_values: Tensor, gamma: float, lam: float) -> None: ...
    def mini_batch_generator(self, num_mini_batches: int,
                             num_epochs: int = ...) -> Iterator[Tuple[Any, ...]]: ...
    def clear(self) -> None: ...
