"""Value/advantage/TD-error arithmetic specialized to ``TrainerDependencies``
-- a thin wrapper over ``core.gadget.training.value_calculator``'s free
functions.
"""
from __future__ import annotations

from dataclasses import dataclass

from src.chapters.ch11.domain.environment.state_lunar import StateLunar
from src.chapters.ch11.domain.trainer.experience_lunar import ExperienceLunar
from src.chapters.ch11.domain.trainer.trainer_dependencies_lunar import TrainerDependencies
from src.core.gadget.training.value_calculator import (
    calculate_advantage,
    calculate_many_steps_value,
    calculate_temporal_difference_error,
)

VALUE_TERM = 0.0


@dataclass(frozen=True)
class ValueCalculatorLunar:
    dependencies: TrainerDependencies

    @staticmethod
    def of(dependencies: TrainerDependencies) -> "ValueCalculatorLunar":
        return ValueCalculatorLunar(dependencies)

    def value_of_taking_action(self, state_future: StateLunar, sum_rewards: float) -> float:
        agent = self.dependencies.agent
        parameters = self.dependencies.trainer_parameters
        return calculate_many_steps_value(sum_rewards, parameters.gamma_pow_n(), agent.read_critic(state_future))

    def calc_advantage(self, agent, state: StateLunar, value: float) -> float:
        value_critic = agent.read_critic(state)
        return calculate_advantage(value, value_critic)

    def calc_temporal_difference_error(self, experience: ExperienceLunar) -> float:
        agent = self.dependencies.agent
        value_critic = agent.read_critic(experience.state)
        v_next = VALUE_TERM if experience.is_transition_to_terminal() else agent.read_critic(experience.state_new())
        return calculate_temporal_difference_error(
            experience.reward(), self.dependencies.get_gamma(), v_next, value_critic)

    def calc_temporal_difference_error_best_action(self, experience: ExperienceLunar) -> float:
        agent = self.dependencies.agent
        env = self.dependencies.environment
        a_best = agent.choose_action_no_exploration(experience.state)
        sr = env.step(experience.state, a_best)
        return self.calc_temporal_difference_error(ExperienceLunar.of(experience.state, a_best, sr))
