"""First-visit Monte Carlo state-ACTION-value prediction (the dice
implementation's evaluator).

Identical algorithm shape to ``StatePolicyEvaluationMc`` (see that
module's docstring for the backward-return / first-visit / pre-update
error rules); the only difference is that ``state_action_memory`` is
read/written keyed by ``(state, action)`` rather than by ``state`` alone.
First-visit is still determined from ``exp.state`` alone (matching the
Java source), not from the ``(state, action)`` pair.
"""
from __future__ import annotations

from dataclasses import dataclass

from src.chapters.ch5.domain.environment.environment_mc import ExperienceMc
from src.chapters.ch5.domain.policy_evaluator.evaluator_dependencies import EvaluatorDependencies
from src.chapters.ch5.domain.policy_evaluator.experiences_info import is_first_visit
from src.core.gadget.cond.counter import Counter


@dataclass
class StateActionPolicyEvaluationMc:
    dependencies: EvaluatorDependencies

    @staticmethod
    def of(dependencies: EvaluatorDependencies) -> "StateActionPolicyEvaluationMc":
        return StateActionPolicyEvaluationMc(dependencies)

    def evaluate(self) -> None:
        d = self.dependencies
        counter = Counter.of_max_count(d.settings.n_iterations)
        d.error_list.clear()
        while counter.is_not_exceeded():
            state_start = d.start_state_supplier.get_start_state()
            experiences = d.episode_generator.generate(state_start)
            self._update_memory_from_experiences(experiences, counter.count)
            counter.increase()

    def _update_memory_from_experiences(self, experiences: list[ExperienceMc], n_iter: int) -> None:
        d = self.dependencies
        sum_rewards = 0.0
        for i in range(len(experiences) - 1, -1, -1):
            exp = experiences[i]
            sum_rewards = d.settings.gamma * sum_rewards + exp.step_return.reward
            if is_first_visit(exp.state, i, experiences):
                value = d.state_action_memory.read(exp.state, exp.action)
                lr = d.learning_rate.calc_out(n_iter)
                d.state_action_memory.write(exp.state, exp.action, value + lr * (sum_rewards - value))
                d.error_list.append(abs(sum_rewards - value))
