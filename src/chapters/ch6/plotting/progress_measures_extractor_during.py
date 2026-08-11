"""Builds one ``ProgressMeasures`` per episode for the during-episode trainer.

``td_error`` is recomputed independently via ``ReturnCalculator`` AFTER the
online updates already happened, so it reflects staleness at recording
time, not the actual update magnitudes. ``td_best_action`` is hard-coded to
``0.0`` -- never actually computed for this trainer, unlike the
after-episode trainer's genuine value (a real Java quirk, preserved as-is).
"""
from __future__ import annotations

from src.chapters.ch6.domain.trainer_dep.return_calculator import ReturnCalculator
from src.core.gridrl.episode_grid_info import EpisodeGridInfo
from src.core.gridrl.experience_grid import ExperienceGrid
from src.core.plotting_rl.progress_plotting.progress_measures import ProgressMeasures


class ProgressMeasuresExtractorDuring:
    def __init__(self, dependencies, return_calculator: ReturnCalculator) -> None:
        self.dependencies = dependencies
        self.return_calculator = return_calculator

    @staticmethod
    def of(dependencies) -> "ProgressMeasuresExtractorDuring":
        return ProgressMeasuresExtractorDuring(dependencies, ReturnCalculator.of(dependencies))

    def get_progress_measures(self, experiences: list[ExperienceGrid]) -> ProgressMeasures:
        info = EpisodeGridInfo.of(experiences)
        errors = self._get_td_errors(experiences)
        return ProgressMeasures(
            sum_rewards=info.sum_rewards(),
            n_steps=info.n_steps(),
            td_error=sum(errors) / len(errors),
            td_best_action=0.0,
        )

    def _get_td_errors(self, experiences: list[ExperienceGrid]) -> list[float]:
        td_errors = []
        for t, exp in enumerate(experiences):
            value_sa = self.dependencies.agent.read(exp.state, exp.action)
            return_at_tau = self.return_calculator.calculate_return_at_tau(t, experiences)
            td_errors.append(abs(return_at_tau - value_sa))
        return td_errors
