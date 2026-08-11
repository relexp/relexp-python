"""Computes the n-step Sarsa return ``G`` at a given time ``tau``.

Used directly by the during-episode path (``MultiStepMemoryUpdater``).
Applies an EXPLICIT ``gamma ** (step_future_exp - tau)`` power to the
bootstrap term -- unlike the after-episode/state-predictor path's agents,
whose own ``calculate_value_target`` applies no extra gamma power beyond
what is already baked into the windowed ``sum_rewards`` (see
``multi_step_results_generator.py``). This asymmetry is real Java behavior,
unobservable at ``gamma=1`` (every ch6 factory uses ``gamma=1``) but exact
at ``gamma != 1`` -- preserved deliberately, not "fixed" to be consistent
between the two paths.
"""
from __future__ import annotations

from src.chapters.ch6.domain.trainer_dep.episode_info import EpisodeInfo
from src.core.gridrl.experience_grid import ExperienceGrid


class ReturnCalculator:
    def __init__(self, dependencies) -> None:
        self.dependencies = dependencies

    @staticmethod
    def of(dependencies) -> "ReturnCalculator":
        return ReturnCalculator(dependencies)

    def calculate_return_at_tau(self, tau: int, experiences: list[ExperienceGrid]) -> float:
        self._check_tau(tau, experiences)
        info = EpisodeInfo.of(experiences)
        params = self.dependencies.trainer_parameters
        backup_horizon = params.backup_horizon
        gamma = params.gamma
        step_future_exp = tau + backup_horizon
        n_steps_epis = info.n_steps()

        g = self._return_from_rewards_in_horizon(experiences, tau, step_future_exp, n_steps_epis, gamma)
        g = self._add_state_action_value_of_future_step(info, tau, step_future_exp, gamma, g)
        return g

    @staticmethod
    def _return_from_rewards_in_horizon(experiences: list[ExperienceGrid], tau: int, step_future_exp: int,
                                         n_steps_epis: int, gamma: float) -> float:
        g = 0.0
        for k in range(tau, min(step_future_exp - 1, n_steps_epis - 1) + 1):
            g += gamma ** (k - tau) * experiences[k].reward()
        return g

    def _add_state_action_value_of_future_step(self, info: EpisodeInfo, tau: int, step_future_exp: int,
                                                gamma: float, g: float) -> float:
        if not info.is_index_outside(step_future_exp):
            exp_future = info.experience_at_time(step_future_exp)
            g += gamma ** (step_future_exp - tau) * self.dependencies.agent.read(exp_future.state, exp_future.action)
        return g

    @staticmethod
    def _check_tau(tau: int, experiences: list[ExperienceGrid]) -> None:
        if not (0 <= tau < len(experiences)):
            raise ValueError(f"tau out of bounds, tau={tau}, nExperiences={len(experiences)}")
