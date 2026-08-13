"""Q-Learning trainer wrapped with a safety layer that substitutes a
non-failing action whenever the agent proposes a previously-failing one.

Per step: the environment is stepped with the CORRECTED action, and the
TD fit updates Q(state, action_corrected). After the episode, the
fail-learner may grow the safety layer and the penalizer separately
overwrites Q(state, action_agent) -- the ORIGINALLY PROPOSED action --
with an unconditional penalty: two different Q-value keys, two different
mechanisms. The recorded SIZE_MEMORY measure is captured AFTER the
fail-learner's update for that same episode.
"""
from __future__ import annotations

from typing import Callable, List

from src.chapters.ch7.domain.fail_learner.fail_learner import fail_learner_active, fail_learner_passive
from src.chapters.ch7.domain.safety_layer.safety_layer import SafetyLayer
from src.chapters.ch7.domain.trainer.agent_memory_penalizer_corrected_action import (
    AgentMemoryPenalizerCorrectedAction,
)
from src.chapters.ch7.domain.trainer.experience_grid_corrected_action import ExperienceGridCorrectedAction
from src.chapters.ch7.domain.trainer.progress_measure_extractor_safe import ProgressMeasureExtractorSafe
from src.core.gridrl.experience_grid import ExperienceGrid
from src.core.gridrl.state_grid import StateGrid
from src.core.gridrl.trainer_grid_dependencies import TrainerGridDependencies
from src.core.plotting_rl.progress_plotting.recorder_progress_measures import RecorderProgressMeasures

FailLearner = Callable[[SafetyLayer, List[ExperienceGridCorrectedAction]], None]


class TrainerOneStepTdQLearningWithSafety:
    def __init__(self, dependencies: TrainerGridDependencies, recorder: RecorderProgressMeasures,
                 safety_layer: SafetyLayer, fail_learner: FailLearner) -> None:
        self.dependencies = dependencies
        self.recorder = recorder
        self.safety_layer = safety_layer
        self.fail_learner = fail_learner

    @staticmethod
    def given_safety_layer_of(dependencies: TrainerGridDependencies,
                               safety_layer: SafetyLayer) -> "TrainerOneStepTdQLearningWithSafety":
        return TrainerOneStepTdQLearningWithSafety._create(dependencies, safety_layer, fail_learner_passive)

    @staticmethod
    def active_learner_of(dependencies: TrainerGridDependencies) -> "TrainerOneStepTdQLearningWithSafety":
        return TrainerOneStepTdQLearningWithSafety._create(
            dependencies, SafetyLayer.empty(dependencies), fail_learner_active)

    @staticmethod
    def _create(dependencies: TrainerGridDependencies, safety_layer: SafetyLayer,
                fail_learner: FailLearner) -> "TrainerOneStepTdQLearningWithSafety":
        return TrainerOneStepTdQLearningWithSafety(
            dependencies, RecorderProgressMeasures.empty(), safety_layer, fail_learner)

    def train(self) -> None:
        d = self.dependencies
        self.recorder.clear()
        extractor = ProgressMeasureExtractorSafe.of()
        penalizer = AgentMemoryPenalizerCorrectedAction.of(d)
        for ei in range(d.get_nof_episodes()):
            s = d.get_start_state()
            experiences = self._run_episode(s, ei)
            self.fail_learner(self.safety_layer, experiences)
            penalizer.penalize(experiences)
            self.recorder.add(extractor.get_progress_measures(experiences, self.safety_layer))

    def _run_episode(self, s: StateGrid, ei: int) -> list[ExperienceGridCorrectedAction]:
        d = self.dependencies
        experiences: list[ExperienceGridCorrectedAction] = []
        d.reset_before_episode()
        while d.not_terminal_state_and_not_too_many_steps(s):
            a = d.choose_action(s, ei)
            a_corrected = self.safety_layer.correct(s, a)
            sr = d.take_action(s, a_corrected)  # learn from the applied action, not the agent's proposal
            e = ExperienceGridCorrectedAction.of_sars(s, a, a_corrected, sr)
            experiences.append(e)
            d.update_agent_memory_from_experience(ExperienceGrid.of_sars(s, a_corrected, sr), ei)
            s = sr.s_next
            d.increase_step_counter()
        return experiences
