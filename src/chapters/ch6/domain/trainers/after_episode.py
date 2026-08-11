"""State-action control with updates applied AFTER the whole episode runs.

Generates the full episode (choosing actions with the CURRENT, still-being-
updated-elsewhere Q-values), then applies one first-visit n-step-Sarsa
update per step -- skipping repeat visits to the same (state, action)
within the same episode, unlike the during-episode trainer.
"""
from __future__ import annotations

from src.chapters.ch6.domain.trainer_dep.episode_generator import EpisodeGeneratorGrid
from src.chapters.ch6.domain.trainer_dep.episode_info import EpisodeInfo
from src.chapters.ch6.domain.trainer_dep.multi_step_results_generator import (
    MultiStepResultsGeneratorGrid,
)
from src.chapters.ch6.plotting.progress_measure_extractor_multi_step import (
    ProgressMeasureExtractorMultiStep,
)
from src.core.gridrl.state_action_grid import StateActionGrid
from src.core.plotting_rl.progress_plotting.recorder_progress_measures import (
    RecorderProgressMeasures,
)


class TrainerStateActionControlAfterEpisode:
    def __init__(self, dependencies, recorder: RecorderProgressMeasures) -> None:
        self.dependencies = dependencies
        self.recorder = recorder

    @staticmethod
    def of(dependencies) -> "TrainerStateActionControlAfterEpisode":
        return TrainerStateActionControlAfterEpisode(dependencies, RecorderProgressMeasures.empty())

    def get_dependencies(self):
        return self.dependencies

    def get_recorder(self) -> RecorderProgressMeasures:
        return self.recorder

    def train(self) -> None:
        d = self.dependencies
        generator = EpisodeGeneratorGrid.of(d)
        ms_generator = MultiStepResultsGeneratorGrid.of(d)
        measure_extractor = ProgressMeasureExtractorMultiStep.of(d)
        self.recorder.clear()
        for i in range(d.trainer_parameters.n_episodes):
            prob_random = d.calc_prob_random_action(i)
            learning_rate = d.calc_learning_rate(i)
            experiences = generator.generate(prob_random)
            ms_results = ms_generator.generate(experiences)
            info = EpisodeInfo.of(experiences)
            self.recorder.add(measure_extractor.get_progress_measures(experiences, ms_results))
            for j, mss in enumerate(ms_results):
                if info.is_first_visit(StateActionGrid.of(mss.state, mss.action), j):
                    d.fit_agent(mss, learning_rate)
