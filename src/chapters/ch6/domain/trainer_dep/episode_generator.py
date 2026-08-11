"""Runs one full Sarsa episode under a fixed exploration rate.

Builds a fresh, local ``Counter`` per call (matching Java's
``EpisodeGeneratorGrid``, which also uses a fresh local counter rather than
the dependencies' shared one).
"""
from __future__ import annotations

from src.core.gadget.cond.counter import Counter
from src.core.gridrl.experience_grid import ExperienceGrid


class EpisodeGeneratorGrid:
    def __init__(self, dependencies) -> None:
        self.dependencies = dependencies

    @staticmethod
    def of(dependencies) -> "EpisodeGeneratorGrid":
        return EpisodeGeneratorGrid(dependencies)

    def generate(self, prob_random: float) -> list[ExperienceGrid]:
        d = self.dependencies
        environment = d.environment
        agent = d.agent
        experiences: list[ExperienceGrid] = []
        state = d.get_start_state()
        action = agent.choose_action(state, prob_random)
        counter = Counter.of_max_count(d.trainer_parameters.n_steps_max)

        while True:
            sr = environment.step(state, action)
            state_after_step = sr.s_next
            action_next = agent.choose_action(state_after_step, prob_random)
            experiences.append(ExperienceGrid.of_sarsa(state, action, sr, action_next))
            action = action_next
            state = state_after_step
            is_terminal = sr.is_terminal
            counter.increase()
            if is_terminal or counter.is_exceeded():
                break
        return experiences
