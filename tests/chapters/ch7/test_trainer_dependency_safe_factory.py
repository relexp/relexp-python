"""Tests for the new ``chapters.ch7.factory.TrainerDependencySafeFactory``.

Java reference: chapters.ch7.factory.TrainerDependencySafeFactory
(C:\\JavaCode\\relexp-java\\src\\main\\java\\chapters\\ch7\\factory\\TrainerDependencySafeFactory.java).

No dedicated Java test exists (exercised only indirectly via
``treasureForTest()`` in every other ch7 test's ``@BeforeEach``). Added
directly per this agent's spec ("parameter handling") because this
factory pins several chapter-7-specific parameter choices that would be
easy to silently drop or default incorrectly (ch7-analysis.md section 6):

* ``penalty_action_correction = -1`` -- NEGATIVE, distinct from
  ``TrainerGridParameters.new_default()``'s core default of ``1.0``.
* Both ``learning_rate_start_and_end`` and
  ``prob_random_action_start_and_end`` decay to 10% of their start value
  (``K_LEARNING_RATE_END == K_PROB_END == 0.1``).
* ``n_steps_max = 100``.
* Agent parameters: ``default_value_state_action = 0``,
  ``discount_factor = 1.0``, ``td_max`` unclipped -- translated as
  ``float("inf")`` per ch7-analysis.md section 4's explicit recommendation
  ("Double.MAX_VALUE... in practice equivalent to Python's existing
  td_max=float('inf') convention").
* ``treasure_for_test()`` == ``treasure(10, 0.9, 0.1)``.
* Reuses chapter 4's unmodified Treasure environment and
  ``StartStateSupplierTreasureMostLeft`` (start state ``(0, 1)``).
"""
import math

import pytest

from src.chapters.ch4.implem.treasure.start_state_suppliers import (
    StartStateSupplierTreasureMostLeft,
)
from src.chapters.ch7.factory.trainer_dependency_safe_factory import (
    K_LEARNING_RATE_END,
    K_PROB_END,
    treasure,
    treasure_for_test,
)
from src.core.gridrl.state_grid import StateGrid

N_EPISODES = 123
LEARNING_RATE_START = 0.4
PROB_RAND_START = 0.8


def test_end_fractions_are_ten_percent():
    assert K_LEARNING_RATE_END == pytest.approx(0.1)
    assert K_PROB_END == pytest.approx(0.1)


def test_penalty_action_correction_is_negative_one():
    dependencies = treasure(N_EPISODES, LEARNING_RATE_START, PROB_RAND_START)
    assert dependencies.trainer_parameters.penalty_action_correction == pytest.approx(-1.0)


def test_n_steps_max_is_100():
    dependencies = treasure(N_EPISODES, LEARNING_RATE_START, PROB_RAND_START)
    assert dependencies.trainer_parameters.n_steps_max == 100


def test_n_episodes_matches_the_supplied_argument():
    dependencies = treasure(N_EPISODES, LEARNING_RATE_START, PROB_RAND_START)
    assert dependencies.trainer_parameters.n_episodes == N_EPISODES


def test_learning_rate_decays_to_ten_percent_of_its_start():
    dependencies = treasure(N_EPISODES, LEARNING_RATE_START, PROB_RAND_START)
    lr_start, lr_end = dependencies.trainer_parameters.learning_rate_start_and_end
    assert lr_start == pytest.approx(LEARNING_RATE_START)
    assert lr_end == pytest.approx(LEARNING_RATE_START * 0.1)


def test_prob_random_action_decays_to_ten_percent_of_its_start():
    dependencies = treasure(N_EPISODES, LEARNING_RATE_START, PROB_RAND_START)
    prob_start, prob_end = dependencies.trainer_parameters.prob_random_action_start_and_end
    assert prob_start == pytest.approx(PROB_RAND_START)
    assert prob_end == pytest.approx(PROB_RAND_START * 0.1)


def test_agent_parameters_are_unclipped_zero_default_undiscounted():
    dependencies = treasure(N_EPISODES, LEARNING_RATE_START, PROB_RAND_START)
    agent_params = dependencies.agent.agent_parameters
    assert agent_params.default_value_state_action == pytest.approx(0.0)
    assert agent_params.discount_factor == pytest.approx(1.0)
    assert math.isinf(agent_params.td_max) and agent_params.td_max > 0


def test_reuses_the_chapter_4_treasure_environment_and_most_left_start_state():
    dependencies = treasure(N_EPISODES, LEARNING_RATE_START, PROB_RAND_START)
    assert dependencies.environment.name() == "Treasure"
    assert dependencies.get_start_state() == StateGrid.of(0, 1)
    assert dependencies.get_start_state() == StartStateSupplierTreasureMostLeft.create().get_start_state()


def test_treasure_for_test_matches_treasure_10_09_01():
    from_helper = treasure_for_test()
    from_explicit = treasure(10, 0.9, 0.1)
    assert from_helper.trainer_parameters.n_episodes == from_explicit.trainer_parameters.n_episodes == 10
    assert (from_helper.trainer_parameters.learning_rate_start_and_end
            == pytest.approx(from_explicit.trainer_parameters.learning_rate_start_and_end))
    assert (from_helper.trainer_parameters.prob_random_action_start_and_end
            == pytest.approx(from_explicit.trainer_parameters.prob_random_action_start_and_end))
