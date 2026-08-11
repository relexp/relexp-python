"""Tests for ``implem.factory.trainer_dependencies_factory_treasure``.

Java reference: chapters.ch6.implem.factory.TrainerDependenciesFactoryTreasure
(C:\\JavaCode\\relexp-java\\src\\main\\java\\chapters\\ch6\\implem\\factory\\TrainerDependenciesFactoryTreasure.java)

No dedicated Java test exists (exercised only indirectly, and even then
only via the entirely-``@Disabled``
``TestTrainerStateActionControlAfterEpisodeTreasure``). Added directly per
this agent's spec ("parameter handling") because ``treasure(...)`` applies
two deliberate, chapter-6-specific overrides on top of chapter 4's default
Treasure environment parameters that would be easy to silently drop
(ch6-analysis.md sections 2/6):

* ``reward_at_fail_pos`` overridden to ``0.0`` (chapter 4's default is
  negative, per ``EnvironmentParametersTreasureFactory.REWARD_FAIL =
  -100.0``) -- Java's own comment: "no penalty for sarsa (on-policy
  learning)".
* ``reward_move`` overridden to ``-1e-2`` (chapter 4's default is
  ``-1.0`` -- a much smaller per-step penalty for the n-step-Sarsa
  setting).

Trainer parameters: ``n_steps_max=100, gamma=1,
prob_random_action_start_and_end=(0.9, 0.1),
learning_rate_start_and_end=(lr, lr*0.1)``, using chapter 4's
``StartStateSupplierTreasureMostLeft``.
"""
import pytest

from src.chapters.ch4.implem.treasure.start_state_suppliers import (
    StartStateSupplierTreasureMostLeft,
)
from src.chapters.ch6.implem.factory.trainer_dependencies_factory_treasure import treasure
from src.core.gridrl.state_grid import StateGrid

BACKUP_HORIZON = 10
N_EPISODES = 50
LEARNING_RATE_START = 0.2


def test_reward_at_fail_pos_is_zeroed_out_for_on_policy_sarsa():
    dependencies = treasure(BACKUP_HORIZON, N_EPISODES, LEARNING_RATE_START)
    fail_state = next(iter(dependencies.environment.informer().parameters.fail_states))
    assert dependencies.environment.informer().reward_at_terminal_pos(fail_state) == pytest.approx(0.0)


def test_reward_move_is_the_small_penalty_not_chapter_4s_default():
    dependencies = treasure(BACKUP_HORIZON, N_EPISODES, LEARNING_RATE_START)
    assert dependencies.environment.informer().reward_move() == pytest.approx(-1e-2)
    assert dependencies.environment.informer().reward_move() != pytest.approx(-1.0)


def test_dependencies_start_at_the_chapter_4_most_left_state():
    dependencies = treasure(BACKUP_HORIZON, N_EPISODES, LEARNING_RATE_START)
    assert dependencies.get_start_state() == StartStateSupplierTreasureMostLeft.create().get_start_state()
    assert dependencies.get_start_state() == StateGrid.of(0, 1)


def test_dependencies_honor_the_supplied_backup_horizon_episodes_and_learning_rate():
    dependencies = treasure(BACKUP_HORIZON, N_EPISODES, LEARNING_RATE_START)
    assert dependencies.backup_horizon() == BACKUP_HORIZON
    assert dependencies.trainer_parameters.n_episodes == N_EPISODES
    assert dependencies.trainer_parameters.learning_rate_start_and_end[0] == pytest.approx(LEARNING_RATE_START)


def test_trainer_parameters_use_gamma_one_and_a_100_step_cap():
    dependencies = treasure(BACKUP_HORIZON, N_EPISODES, LEARNING_RATE_START)
    assert dependencies.trainer_parameters.gamma == pytest.approx(1.0)
    assert dependencies.trainer_parameters.n_steps_max == 100
