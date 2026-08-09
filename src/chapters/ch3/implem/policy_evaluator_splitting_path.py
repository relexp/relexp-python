"""The chapter-3 policy-evaluation loop (prediction, not control).

Java reference: chapters.ch3.implem.splitting_path_problem.PolicyEvaluatorSplittingPath
(C:\\JavaCode\\relexp-java\\src\\main\\java\\chapters\\ch3\\implem\\splitting_path_problem\\PolicyEvaluatorSplittingPath.java)

Per-iteration algorithm (preserve exactly -- see ch3-analysis.md section
6 and ch3-test-notes.md's hand-verified arithmetic tests):

    state = start_state_supplier.get_start_state()   # fresh sample every iteration, no episode concept
    action = policy.choose_action(state)
    sr = environment.step(state, action)
    value_next = memory.read(sr.s_next)               # bootstraps off the NEXT state, even if terminal
    value_tar = discount_factor * value_next + reward  # reward added AFTER discounting value_next
    lr = learning_rate.calc_out(i)                     # function of the ITERATION index, not visit count
    memory.fit(state, value_tar, lr)
    error_list.append(abs(value_tar - memory.read(state)))  # POST-update residual -- a deliberate Java
                                                              # quirk (re-reads memory AFTER fit already
                                                              # wrote the new value), preserved as-is per
                                                              # CLAUDE.md's "preserve observable Java
                                                              # behavior" -- do not "clean up" to the more
                                                              # natural pre-update TD error.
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
