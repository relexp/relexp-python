"""The chapter-3 policy-evaluation loop (prediction, not control).

Each iteration samples a fresh start state (no episode concept),
bootstraps off the next state's value, and records the TD error by
re-reading memory AFTER the fit has already written the new value -- a
deliberate quirk, not a bug.
"""
from __future__ import annotations

from src.chapters.ch3.implem.evaluator_dependencies import EvaluatorDependencies
from src.chapters.ch3.policies.splitting_path_policy import SplittingPathPolicyI


class PolicyEvaluatorSplittingPath:
    def __init__(self, dependencies: EvaluatorDependencies) -> None:
        self.dependencies = dependencies

    @staticmethod
    def of(dependencies: EvaluatorDependencies) -> "PolicyEvaluatorSplittingPath":
        return PolicyEvaluatorSplittingPath(dependencies)

    def evaluate(self, policy: SplittingPathPolicyI) -> None:
        d = self.dependencies
        d.error_list.clear()
        for i in range(d.n_fits):
            state = d.start_state_supplier.get_start_state()
            action = policy.choose_action(state)
            sr = d.environment.step(state, action)
            value_next = d.memory.read(sr.s_next)
            value_tar = d.discount_factor * value_next + sr.reward
            lr = d.learning_rate.calc_out(i)
            d.memory.fit(state, value_tar, lr)
            d.error_list.append(abs(value_tar - d.memory.read(state)))
