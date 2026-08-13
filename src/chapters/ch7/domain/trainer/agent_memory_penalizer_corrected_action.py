"""Overwrites Q(state, ORIGINALLY PROPOSED action) with an unconditional
additive penalty for every corrected experience in an episode.

Unlike the TD fit (which updates Q(state, action_corrected) via the
learning rate), this write is a plain ``value_old + penalty`` overwrite
that never goes through ``agent.fit_memory``.
"""
from __future__ import annotations

from src.chapters.ch7.domain.trainer.experience_grid_corrected_action import ExperienceGridCorrectedAction
from src.core.gridrl.state_action_grid import StateActionGrid
from src.core.gridrl.trainer_grid_dependencies import TrainerGridDependencies


class AgentMemoryPenalizerCorrectedAction:
    def __init__(self, dependencies: TrainerGridDependencies) -> None:
        self.dependencies = dependencies

    @staticmethod
    def of(dependencies: TrainerGridDependencies) -> "AgentMemoryPenalizerCorrectedAction":
        return AgentMemoryPenalizerCorrectedAction(dependencies)

    def penalize(self, experiences: list[ExperienceGridCorrectedAction]) -> None:
        agent = self.dependencies.agent
        memory = agent.memory
        penalty = self.dependencies.trainer_parameters.penalty_action_correction
        for e in experiences:
            if e.is_corrected():
                sa = StateActionGrid.of(e.state(), e.action_agent())
                value_old = memory.read(sa)
                memory.write(sa, value_old + penalty)
