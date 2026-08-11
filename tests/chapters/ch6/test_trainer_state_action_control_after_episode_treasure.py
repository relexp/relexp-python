"""Smoke tests for ``TrainerStateActionControlAfterEpisode`` on the Treasure
environment, at a reduced episode count.

Java reference: chapters.ch6.domain.trainers.after_episode.TrainerStateActionControlAfterEpisode
Java test: TestTrainerStateActionControlAfterEpisodeTreasure.java -- ENTIRELY
``@Disabled`` (including its ``@BeforeEach``), with a class-level TODO
"remove this test - not using multi step for treasure". Its book-scale
setup (100,000 episodes) and its two parameterized assertion sets are
placeholder/unverified data, not trustworthy expectations to port
(ch6-analysis.md section 7/9: "no working assertion data to port... should
note its existence/intent... but should note its existence... rather than
either blindly porting disabled assertions as active, or skipping treasure
coverage entirely").

This file is a NEW, from-scratch smoke test at a small episode count
(per this agent's spec: "do not run long book-scale experiments in
ordinary tests") confirming the after-episode + Treasure combination --
which otherwise has ZERO working test coverage in Java -- actually trains
without raising and produces sane result shapes, without asserting any
specific converged Q-values (which would need a much larger, book-scale
budget to be meaningful, exactly why the Java authors disabled their own
attempt at this).
"""
import math

import pytest

from src.chapters.ch6.domain.trainers.after_episode import TrainerStateActionControlAfterEpisode
from src.chapters.ch6.implem.factory.trainer_dependencies_factory_treasure import treasure

N_EPISODES = 300
BACKUP_HORIZON = 1
LEARNING_RATE_START = 0.1


@pytest.fixture(scope="module")
def trained_trainer():
    dependencies = treasure(BACKUP_HORIZON, N_EPISODES, LEARNING_RATE_START)
    trainer = TrainerStateActionControlAfterEpisode.of(dependencies)
    trainer.train()
    return trainer


def test_training_runs_without_raising_and_populates_the_recorder(trained_trainer):
    assert len(trained_trainer.recorder.measures_list) == N_EPISODES


def test_agent_memory_is_no_longer_empty_after_training(trained_trainer):
    agent = trained_trainer.get_dependencies().agent
    assert agent.get_memory().get_number_of_fitted_state_actions() > 0


def test_learned_values_are_finite_numbers_not_nan_or_inf(trained_trainer):
    agent = trained_trainer.get_dependencies().agent
    for pm in trained_trainer.recorder.measures_list:
        assert math.isfinite(pm.sum_rewards)
        assert math.isfinite(pm.td_error)
