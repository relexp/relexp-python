"""Builds one ``ProgressMeasures`` summary per episode from its
experiences and (optionally) the episode's precomputed
``MultiStepResult`` list.

When ``results`` is ``None`` (a defensive branch never exercised by the
real training loop), ``grad_mean``/``grad_mean_clipped`` default to 0 for
every experience. When ``results`` IS available, ``grad_mean_clipped`` is
populated with the SAME value as ``grad_mean`` (both derived from the
clipped gradient) -- matches Java exactly, not a bug to "fix".
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

from src.chapters.ch11.domain.trainer.experience_lunar import ExperienceLunar
from src.chapters.ch11.domain.trainer.episode_info import EpisodeInfo
from src.chapters.ch11.domain.trainer.multi_step_result import MultiStepResult
from src.chapters.ch11.domain.trainer.trainer_dependencies_lunar import TrainerDependencies
from src.chapters.ch11.domain.trainer.value_calculator_lunar import ValueCalculatorLunar
from src.core.plotting_rl.progress_plotting.progress_measures import ProgressMeasures


@dataclass(frozen=True)
class ProgressMeasuresFactory:
    dependencies: TrainerDependencies
    calculator: ValueCalculatorLunar

    @staticmethod
    def of(dependencies: TrainerDependencies) -> "ProgressMeasuresFactory":
        return ProgressMeasuresFactory(dependencies, ValueCalculatorLunar.of(dependencies))

    def get_measures(
            self, experiences: list[ExperienceLunar], results: Optional[list[MultiStepResult]],
    ) -> ProgressMeasures:
        agent = self.dependencies.agent
        ap = agent.agent_parameters
        td_list: list[float] = []
        td_clipped_list: list[float] = []
        td_best_action_list: list[float] = []
        std_list: list[float] = []
        grad_mean_list: list[float] = []
        grad_mean_clipped_list: list[float] = []

        for index, experience in enumerate(experiences):
            td0 = self.calculator.calc_temporal_difference_error(experience)
            td = ap.clip_td_error(td0)
            td_best_action = self.calculator.calc_temporal_difference_error_best_action(experience)
            td_list.append(abs(td0))
            td_clipped_list.append(abs(td))
            td_best_action_list.append(abs(td_best_action))

            std_list.append(agent.read_actor(experience.state).std)

            if results is None:
                grad_mean_list.append(0.0)
                grad_mean_clipped_list.append(0.0)
            else:
                adv = results[index].advantage
                grad = agent.gradient_mean_and_log_std(experience.state, experience.action)
                grad_clipped = grad.clip(ap.grad_mean_max, ap.grad_std_max)
                grad_mean_list.append(grad_clipped.mean * adv)
                grad_mean_clipped_list.append(grad_clipped.mean * adv)

        info = EpisodeInfo.of(experiences)
        return ProgressMeasures(
            sum_rewards=info.sum_rewards(),
            n_steps=info.n_steps(),
            td_error=_average(td_list),
            td_error_clipped=_average(td_clipped_list),
            grad_mean=_average(grad_mean_list),
            grad_mean_clipped=_average(grad_mean_clipped_list),
            std_actor=_average(std_list),
            td_best_action=_average(td_best_action_list),
        )


def _average(values: list[float]) -> float:
    if not values:
        raise ValueError("No values to average")
    return sum(values) / len(values)
