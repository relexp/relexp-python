"""Default agent hyperparameters, including the actor/critic kernel
sigmas derived from the environment's y/speed ranges (a wider kernel grid
for a wider state space, holding the *relative* kernel spread constant).
"""
from __future__ import annotations

from src.chapters.ch11.domain.agent.agent_parameters_lunar import AgentParameters
from src.chapters.ch11.domain.environment.lunar_parameters import LunarParameters

REL_SIGMA = 0.75
N_KERNELS_Y = 6
N_KERNELS_SPD = 6
INIT_WEIGHT_LOG_STD = 0.25  # set so std starts at approx 5
GRAD_MEAN_MAX = 0.1
GRAD_STD_MAX = 0.01  # small => std decreases slowly
TD_MAX = 10.0
ADV_MAX = 10.0


def new_default(ep: LunarParameters) -> AgentParameters:
    sigma_y = _sigma_y(ep, N_KERNELS_Y)
    sigma_spd = _sigma_spd(ep, N_KERNELS_SPD)
    return AgentParameters(
        n_kernels_y=N_KERNELS_Y,
        n_kernels_speed=N_KERNELS_SPD,
        gammas=(_gamma(sigma_y), _gamma(sigma_spd)),
        init_weight_log_std=INIT_WEIGHT_LOG_STD,
        grad_mean_max=GRAD_MEAN_MAX,
        grad_std_max=GRAD_STD_MAX,
        td_max=TD_MAX,
        adv_max=ADV_MAX,
    )


def _sigma_spd(ep: LunarParameters, n_kernels_spd: int) -> float:
    return REL_SIGMA * (ep.spd_max - (-ep.spd_max)) / (n_kernels_spd - 1)


def _sigma_y(ep: LunarParameters, n_kernels_y: int) -> float:
    return REL_SIGMA * (ep.y_max - ep.y_surface) / (n_kernels_y - 1)


def _gamma(sigma: float) -> float:
    """Sigma is like the radius of a kernel's bump; gamma controls how
    quickly it decays away from the center."""
    return 1.0 / (2.0 * sigma * sigma)
