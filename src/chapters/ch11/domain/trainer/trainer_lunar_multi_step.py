"""The n-step (multi-step) advantage actor-critic trainer.

Per episode: roll out the whole episode first, then generate ALL of its
n-step results at once from the PRE-UPDATE agent (both actor and critic
reads happen once, before any fitting for this episode begins), then loop
over steps in order and fit critic then actor immediately for each step
-- fits happen incrementally within the episode, but every target/
advantage was computed up front. This is not "recompute targets fresh
each step" nor "batch-fit the whole episode at once".
"""
from __future__ import annotations

from dataclasses import dataclass

from src.chapters.ch11.domain.trainer.episode_creator import EpisodeCreator
from src.chapters.ch11.domain.trainer.multi_step_result import MultiStepResult
from src.chapters.ch11.domain.trainer.multi_step_results_generator import MultiStepResultsGenerator
from src.chapters.ch11.domain.trainer.trainer_dependencies_lunar import TrainerDependencies
from src.chapters.ch11.domain.trainer.training_data_creator import TrainingDataCreator
from src.chapters.ch11.factory.progress_measures_factory import ProgressMeasuresFactory
from src.core.plotting_rl.progress_plotting.recorder_progress_measures import RecorderProgressMeasures


@dataclass
class TrainerLunarMultiStep:
    dependencies: TrainerDependencies
    recorder: RecorderProgressMeasures

    @staticmethod
    def of(dependencies: TrainerDependencies) -> "TrainerLunarMultiStep":
        return TrainerLunarMultiStep(dependencies, RecorderProgressMeasures.empty())

    def train(self) -> None:
        ep_creator = EpisodeCreator.of(self.dependencies)
        measures_factory = ProgressMeasuresFactory.of(self.dependencies)
        msr_generator = MultiStepResultsGenerator.of(self.dependencies)
        self.recorder.clear()
        for _ in range(self.dependencies.get_nof_episodes()):
            experiences = ep_creator.create()
            results = msr_generator.generate(experiences)
            self._fit(results)
            self.recorder.add(measures_factory.get_measures(experiences, results))

    def _fit(self, results: list[MultiStepResult]) -> None:
        data_creator = TrainingDataCreator.of(self.dependencies)
        agent = self.dependencies.agent
        for step in range(len(results)):
            data = data_creator.create(results, step)
            agent.fit_critic(data.data_critic)
            agent.fit_actor(data.data_mean, data.data_std)
