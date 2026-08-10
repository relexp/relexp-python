"""Forward-simulates one Monte Carlo episode: repeatedly asks the policy
for an action and steps the environment until a terminal state is
reached.

No maximum-step guard, matching the Java source -- a policy/environment
pair that never reaches a terminal state would loop forever. Safe for
all three chapter-5 environments (walk, dice, splitting), each of which
terminates almost surely or by construction.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from src.chapters.ch5.domain.environment.environment_mc import ExperienceMc


@dataclass
class EpisodeGenerator:
    environment: Any
    policy: Any

    @staticmethod
    def of(environment: Any, policy: Any) -> "EpisodeGenerator":
        return EpisodeGenerator(environment, policy)

    def generate(self, state_start: Any) -> list[ExperienceMc]:
        experiences: list[ExperienceMc] = []
        state = state_start
        is_terminal = False
        while not is_terminal:
            action = self.policy.choose_action(state)
            sr = self.environment.step(state, action)
            experiences.append(ExperienceMc.of(state, action, sr))
            state = sr.s_next
            is_terminal = sr.is_terminal
        return experiences
