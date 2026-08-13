"""Builds one ``ProgressMeasures`` per episode: total return, step count,
and the safety layer's current fail-memory size.

``n_memory`` is a live read of ``safety_layer.memory_size()`` at call
time, not cached -- callers control the ordering (e.g. calling this after
the fail-learner's update) by choosing when to call this.
"""
from __future__ import annotations

from src.chapters.ch7.domain.safety_layer.safety_layer import SafetyLayer
from src.chapters.ch7.domain.trainer.experience_grid_corrected_action import ExperienceGridCorrectedAction
from src.core.plotting_rl.progress_plotting.progress_measures import ProgressMeasures


class ProgressMeasureExtractorSafe:
    @staticmethod
    def of() -> "ProgressMeasureExtractorSafe":
        return ProgressMeasureExtractorSafe()

    def get_progress_measures(self, experiences: list[ExperienceGridCorrectedAction],
                               safety_layer: SafetyLayer) -> ProgressMeasures:
        return ProgressMeasures(
            sum_rewards=sum(e.experience_grid.reward() for e in experiences),
            n_steps=len(experiences),
            n_memory=safety_layer.memory_size(),
        )
