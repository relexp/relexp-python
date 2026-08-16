"""Agent-side hyperparameters: kernel-grid sizes/widths for the actor and
critic RBF networks, the actor's initial log-std weight, gradient-clip
bounds for the actor, and TD-error/advantage clip bounds.
"""
from __future__ import annotations

from dataclasses import dataclass

from src.core.util.math_util import clip


@dataclass(frozen=True)
class AgentParameters:
    n_kernels_y: int
    n_kernels_speed: int
    gammas: tuple[float, float]  # RBF kernel widths for (y, spd)
    init_weight_log_std: float
    grad_mean_max: float
    grad_std_max: float
    td_max: float
    adv_max: float

    def clip_advantage(self, adv: float) -> float:
        return clip(adv, -self.adv_max, self.adv_max)

    def clip_td_error(self, error: float) -> float:
        return clip(error, -self.td_max, self.td_max)
