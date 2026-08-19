"""Steps the environment through a fixed action sequence and accumulates a
discounted return, optionally bootstrapped by the long memory's value
estimate of the final (non-terminal) state -- this is how a shallow
rollout (too short to reach a terminal state) is extended with a learned
value estimate instead of always rolling out to termination.

DECISION (ch14-conversion-notes.md): Java computes ``nSteps`` from
``rewards.size()`` AFTER the bootstrap value has been conditionally
appended to ``rewards`` -- so ``n_steps`` over-counts by exactly 1
whenever a rollout ends non-terminal (the bootstrap value counts as a
"step"). This port preserves that exact behavior rather than "fixing"
``n_steps`` to only count real environment steps, per this project's
default preserve-Java-behavior guidance; no production code path or
shipped test reads ``n_steps`` for anything besides diagnostics/a
weaker-than-real-count comparison that holds either way.
"""
from __future__ import annotations

from typing import List

from src.chapters.ch14.domain.planner.rolling_result import RollingResult
from src.core.util.math_util import discounted_sum


class ActionSequenceRoller:
    def __init__(self, environment, interpreter, trainer_settings):
        self.environment = environment
        self.interpreter = interpreter
        self.trainer_settings = trainer_settings

    @staticmethod
    def of(environment, interpreter, trainer_settings) -> "ActionSequenceRoller":
        return ActionSequenceRoller(environment, interpreter, trainer_settings)

    def roll(self, s, actions: List, memory) -> RollingResult:
        if not actions:
            raise ValueError("no actions provided")
        rewards: List[float] = []
        sr = None
        for a in actions:
            sr = self.environment.step(s, a)
            rewards.append(sr.reward)
            if sr.is_terminal:
                break
            s = sr.state_new

        self._maybe_add_long_memory_value(memory, sr, rewards)
        acc_rewards = discounted_sum(rewards, self.trainer_settings.gamma)
        return RollingResult(
            acc_rewards=acc_rewards,
            is_end_terminal=sr.is_terminal,
            is_end_fail=sr.is_fail,
            n_steps=len(rewards),
        )

    def _maybe_add_long_memory_value(self, memory, sr, rewards: List[float]) -> None:
        if not sr.is_terminal:
            rewards.append(memory.read(self.interpreter.interpret(sr.state_new)))
