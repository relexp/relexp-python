"""Preset cannon trainer parameters."""
from __future__ import annotations

from src.chapters.ch10.cannon.domain.trainer.trainer_parameters_cannon import TrainerParametersCannon


def for_test() -> TrainerParametersCannon:
    return TrainerParametersCannon(
        denom_min_grad_log=1e-5, n_episodes=1000, learning_rate_start=0.01, learning_rate_end=0.01)


def for_running() -> TrainerParametersCannon:
    return TrainerParametersCannon(
        denom_min_grad_log=1e-3, n_episodes=10_000, learning_rate_start=1e-3, learning_rate_end=1e-4)


def animation() -> TrainerParametersCannon:
    return TrainerParametersCannon(
        denom_min_grad_log=1e-3, n_episodes=1000, learning_rate_start=0.5, learning_rate_end=0.5)
