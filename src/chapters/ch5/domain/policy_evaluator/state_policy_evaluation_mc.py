"""First-visit Monte Carlo state-VALUE prediction.

For each of ``settings.n_iterations`` episodes: generate a full episode,
then walk it BACKWARDS accumulating the discounted return
(``sum_rewards = gamma*sum_rewards + reward``), and at each state's first
(earliest forward-chronological) visit, update ``state_memory`` toward
that return using the iteration-indexed decaying learning rate. The
recorded error is the PRE-update TD error (target minus the value read
before the write) -- a different convention from chapter 3's
``PolicyEvaluatorSplittingPath`` (which records the POST-update
residual); this is a genuine difference between the two chapters, not a
bug to unify.
"""
from __future__ import annotations

from dataclasses import dataclass

from src.chapters.ch5.domain.environment.environment_mc import ExperienceMc
from src.chapters.ch5.domain.policy_evaluator.evaluator_dependencies import EvaluatorDependencies
from src.chapters.ch5.domain.policy_evaluator.experiences_info import is_first_visit
from src.core.gadget.cond.counter import Counter


@dataclass
class StatePolicyEvaluationMc:
    dependencies: EvaluatorDependencies

    @staticmethod
    def of(dependencies: EvaluatorDependencies) -> "StatePolicyEvaluationMc":
        return StatePolicyEvaluationMc(dependencies)

    def evaluate(self) -> None:
        d = self.dependencies
        counter = Counter.of_max_count(d.settings.n_iterations)
        d.error_list.clear()
        while counter.is_not_exceeded():
            state_start = d.start_state_supplier.get_start_state()
            experiences = d.episode_generator.generate(state_start)
            self._update_memory_from_experiences(experiences, counter.count)
            counter.increase()

    def _update_memory_from_experiences(self, experiences: list[ExperienceMc], i_iter: int) -> None:
        d = self.dependencies
        sum_rewards = 0.0
        for i in range(len(experiences) - 1, -1, -1):
            exp = experiences[i]
            sum_rewards = d.settings.gamma * sum_rewards + exp.step_return.reward
            state = exp.state
            if is_first_visit(state, i, experiences):
                value = d.state_memory.read(state)
                lr = d.learning_rate.calc_out(i_iter)
                d.state_memory.write(state, value + lr * (sum_rewards - value))
                d.error_list.append(abs(sum_rewards - value))
