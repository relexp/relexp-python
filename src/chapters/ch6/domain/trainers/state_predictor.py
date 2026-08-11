"""Fits state-action values toward the n-step return under a FIXED policy.

Not control: the episodes are generated with a CONSTANT ``PROB_RANDOM=0.1``
exploration rate, ignoring the dependencies' own decaying
``prob_random_action`` schedule entirely -- a deliberate chapter-specific
choice (state *prediction* under a fixed exploring policy, to show that a
larger backup horizon reduces bias/variance of the estimate). Every step of
every episode is fit, with no first-visit gating.
"""
from __future__ import annotations

from src.chapters.ch6.domain.trainer_dep.episode_generator import EpisodeGeneratorGrid
from src.chapters.ch6.domain.trainer_dep.multi_step_results_generator import (
    MultiStepResultsGeneratorGrid,
)
from src.core.gadget.math.logarithmic_decay import LogarithmicDecay

PROB_RANDOM = 0.1


class TrainerStatePredictor:
    def __init__(self, dependencies) -> None:
        self.dependencies = dependencies

    @staticmethod
    def of(dependencies) -> "TrainerStatePredictor":
        return TrainerStatePredictor(dependencies)

    def get_dependencies(self):
        return self.dependencies

    def train(self) -> None:
        d = self.dependencies
        generator = EpisodeGeneratorGrid.of(d)
        lr_start, lr_end = d.trainer_parameters.learning_rate_start_and_end
        dec_learning_rate = LogarithmicDecay.of(lr_start, lr_end, d.trainer_parameters.n_episodes)
        ms_generator = MultiStepResultsGeneratorGrid.of(d)

        for ei in range(d.trainer_parameters.n_episodes):
            experience_list = generator.generate(PROB_RANDOM)
            ms_results = ms_generator.generate(experience_list)
            agent = d.agent
            learning_rate = dec_learning_rate.calc_out(ei)
            for ms in ms_results:
                agent.fit(ms, learning_rate)
