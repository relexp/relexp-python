"""The algorithmic core of the chapter: turns one episode's experiences
into per-step n-step value targets, advantages, and TD errors.

n-step return: ``G(k:k+n) = sum_i gamma^i * R(k+i) + gamma^n * V(S(k+n))``
when ``k+n`` is still inside the episode; otherwise (window runs past the
episode end) it is just the discounted reward sum with NO bootstrap term.
The reward for stepping into a terminal state is included in the sum, but
the value of a terminal/out-of-range future state is never queried.

Off-by-one to preserve exactly: the bootstrap state is
``state_new_at_time(idx_end - 1)`` -- the state stepped INTO after the
last reward-contributing step -- not ``state_at_time(idx_end)``.
Advantage always uses a FRESH critic read of the state the step started
from, taken at generation time (before any of this episode's steps have
been fitted).
"""
from __future__ import annotations

from dataclasses import dataclass

from src.chapters.ch11.domain.environment.state_lunar import StateLunar
from src.chapters.ch11.domain.trainer.episode_info import EpisodeInfo
from src.chapters.ch11.domain.trainer.experience_lunar import ExperienceLunar
from src.chapters.ch11.domain.trainer.multi_step_result import MultiStepResult
from src.chapters.ch11.domain.trainer.trainer_dependencies_lunar import TrainerDependencies
from src.chapters.ch11.domain.trainer.value_calculator_lunar import ValueCalculatorLunar
from src.core.util.math_util import discounted_sum

from typing import Optional


@dataclass(frozen=True)
class MultiStepResultsGenerator:
    dependencies: TrainerDependencies
    calculator: ValueCalculatorLunar

    @staticmethod
    def of(dependencies: TrainerDependencies) -> "MultiStepResultsGenerator":
        return MultiStepResultsGenerator(dependencies, ValueCalculatorLunar.of(dependencies))

    def generate(self, experiences: list[ExperienceLunar]) -> list[MultiStepResult]:
        informer = EpisodeInfo.of(experiences)
        return [self._create_result_at_time(time, informer) for time in range(informer.n_steps())]

    def _create_result_at_time(self, time: int, informer: EpisodeInfo) -> MultiStepResult:
        n_experiences = informer.n_steps()
        parameters = self.dependencies.trainer_parameters
        idx_end = time + parameters.n_steps_horizon
        _validate(time, n_experiences, idx_end)
        rewards = _get_rewards(time, informer, idx_end, n_experiences)
        reward_sum = discounted_sum(rewards, parameters.gamma)
        is_end_outside = idx_end > n_experiences - 1
        state_fut = _get_state_future_optional(informer, is_end_outside, idx_end)
        value_target = (
            self.calculator.value_of_taking_action(state_fut, reward_sum)
            if state_fut is not None else reward_sum)
        e = informer.experience_at_time(time)
        advantage = self.calculator.calc_advantage(self.dependencies.agent, e.state, value_target)
        td_error = self.calculator.calc_temporal_difference_error(e)
        return MultiStepResult(
            step_return=e.step_return,
            state=e.state,
            action=e.action,
            sum_rewards=reward_sum,
            state_future=state_fut,
            value_target=value_target,
            advantage=advantage,
            td_error=td_error,
        )


def _validate(time: int, n_experiences: int, idx_end: int) -> None:
    if not time < n_experiences:
        raise ValueError(f"Non valid start index, time={time}")
    if not idx_end > time:
        raise ValueError(f"Non valid end index, idxEnd={idx_end}, time={time}")


def _get_rewards(time: int, informer: EpisodeInfo, idx_end: int, n_experiences: int) -> list[float]:
    """Rewards over [time, idx_end - 1], clipped to the episode length."""
    end_inclusive = min(idx_end - 1, n_experiences - 1)
    return [informer.reward_at_time(t) for t in range(time, end_inclusive + 1)]


def _get_state_future_optional(
        informer: EpisodeInfo, is_end_state_outside: bool, idx_end: int) -> Optional[StateLunar]:
    return None if is_end_state_outside else informer.state_new_at_time(idx_end - 1)
