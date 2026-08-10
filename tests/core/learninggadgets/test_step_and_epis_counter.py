"""Tests for the new ``core.learninggadgets.StepAndEpisCounter``.

Java reference: core.learninggadgets.StepAndEpisCounter
(C:\\JavaCode\\relexp-java\\src\\main\\java\\core\\learninggadgets\\StepAndEpisCounter.java)

    of(trainerParameters) = of(
        Counter.ofMaxCount(trainerParameters.nStepsMax()),
        Counter.ofMaxCount(trainerParameters.nEpisodes()))

A simple pair of ``Counter``s (see test_counter.py), one capped at
``nStepsMax``, one at ``nEpisodes``. No direct Java test exists; added
per this agent's spec ("episode reset... parameter handling").
"""
import pytest

from src.core.gridrl.trainer_grid_parameters import TrainerGridParameters
from src.core.learninggadgets.step_and_epis_counter import StepAndEpisCounter


def _trainer_params(n_steps_max=10, n_episodes=3):
    return TrainerGridParameters(
        environment_name="Fake", n_steps_max=n_steps_max, n_episodes=n_episodes,
        n_steps_horizon=1, learning_rate_start_and_end=(0.5, 0.5),
        prob_random_action_start_and_end=(0.5, 0.5), penalty_action_correction=1.0,
    )


def test_of_trainer_parameters_caps_step_counter_at_n_steps_max():
    counters = StepAndEpisCounter.of(_trainer_params(n_steps_max=2))
    counters.step_counter.increase()
    counters.step_counter.increase()
    assert counters.step_counter.is_exceeded() is True


def test_of_trainer_parameters_caps_epis_counter_at_n_episodes():
    counters = StepAndEpisCounter.of(_trainer_params(n_episodes=2))
    counters.epis_counter.increase()
    assert counters.epis_counter.is_not_exceeded() is True
    counters.epis_counter.increase()
    assert counters.epis_counter.is_exceeded() is True


def test_step_and_episode_caps_are_independent_counters():
    counters = StepAndEpisCounter.of(_trainer_params(n_steps_max=1, n_episodes=99))
    counters.step_counter.increase()
    assert counters.step_counter.is_exceeded() is True
    assert counters.epis_counter.is_exceeded() is False


def test_n_steps_and_n_episodes_report_the_underlying_counts():
    counters = StepAndEpisCounter.of(_trainer_params(n_steps_max=10, n_episodes=10))
    counters.step_counter.increase()
    counters.step_counter.increase()
    counters.epis_counter.increase()
    assert counters.n_steps() == 2
    assert counters.n_episodes() == 1
