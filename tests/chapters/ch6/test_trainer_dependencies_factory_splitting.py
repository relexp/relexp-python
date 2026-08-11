"""Tests for ``implem.factory.trainer_dependencies_factory_splitting``.

Java reference: chapters.ch6.implem.factory.TrainerDependenciesFactorySplitting
(C:\\JavaCode\\relexp-java\\src\\main\\java\\chapters\\ch6\\implem\\factory\\TrainerDependenciesFactorySplitting.java)

No dedicated Java test exists for this factory (it is only exercised
indirectly via the other ch6 test classes). Added directly per this
agent's spec ("parameter handling") because this factory encodes several
deliberate, chapter-6-specific environment-parameter overrides that are
easy to silently drop in translation (ch6-analysis.md section 6):

* ``given_optimal_policy_splitting`` / ``given_random_policy_splitting``:
  the DEFAULT (unmodified) splitting-path grid parameters, fixed-policy
  (non-learning) agents -- used only for TrainerStatePredictor.
* ``learn_policy_splitting_after_epis``: grid parameters OVERRIDDEN --
  ``reward_move = -1e-2`` (default is 0.0 -- a small per-step penalty to
  encourage shorter paths, present ONLY in the "learn" variants) and
  ``valid_actions`` re-specified as ``[N, S, E]`` (same SET as the default
  ``[N, E, S]``, different order -- may affect ``ActionSelectorGrid``'s
  tie-breaking order, not the set of legal actions). Trainer parameters:
  ``n_steps_max=100, gamma=1, learning_rate=(lr, lr*0.1),
  prob_random_action=(0.9, 0.01)``.
* ``learn_policy_splitting_during_epis``: same as after_epis, with a
  (no-op, self-overriding) re-set of ``prob_random_action_start_and_end``
  and a freshly-rebuilt (functionally identical) environment instance.

Also pins that all four factory functions honor their ``backup_horizon``/
``n_episodes``/``learning_rate_start`` arguments (not silently hard-coded),
since these are the exact three parameters every ch6 runner varies.
"""
import pytest

from src.chapters.ch3.factory.environment_parameters_splitting_factory import (
    REWARD_MOVE as DEFAULT_REWARD_MOVE,
)
from src.chapters.ch6.implem.factory.trainer_dependencies_factory_splitting import (
    given_optimal_policy_splitting,
    given_random_policy_splitting,
    learn_policy_splitting_after_epis,
    learn_policy_splitting_during_epis,
)
from src.core.gridrl.action_grid import ActionGrid
from src.core.gridrl.state_grid import StateGrid

BACKUP_HORIZON = 3
N_EPISODES = 50
LEARNING_RATE_START = 0.2


@pytest.mark.parametrize("factory", [given_optimal_policy_splitting, given_random_policy_splitting])
def test_fixed_policy_dependencies_start_at_the_most_left_state(factory):
    dependencies = factory(BACKUP_HORIZON, N_EPISODES, LEARNING_RATE_START)
    assert dependencies.get_start_state() == StateGrid.of(0, 1)


@pytest.mark.parametrize("factory", [given_optimal_policy_splitting, given_random_policy_splitting])
def test_fixed_policy_dependencies_use_the_default_unmodified_reward_move(factory):
    dependencies = factory(BACKUP_HORIZON, N_EPISODES, LEARNING_RATE_START)
    assert dependencies.environment.informer().reward_move() == pytest.approx(DEFAULT_REWARD_MOVE)


@pytest.mark.parametrize("factory", [given_optimal_policy_splitting, given_random_policy_splitting,
                                      learn_policy_splitting_after_epis, learn_policy_splitting_during_epis])
def test_dependencies_honor_the_supplied_backup_horizon_and_episode_count(factory):
    dependencies = factory(BACKUP_HORIZON, N_EPISODES, LEARNING_RATE_START)
    assert dependencies.backup_horizon() == BACKUP_HORIZON
    assert dependencies.trainer_parameters.n_episodes == N_EPISODES


@pytest.mark.parametrize("factory", [learn_policy_splitting_after_epis, learn_policy_splitting_during_epis])
def test_learn_variants_apply_the_small_move_penalty(factory):
    """ch6-analysis.md section 6: the "learn" factories override
    rewardMove to -1e-2 (default is 0.0), unlike the fixed-policy
    factories -- a real, deliberate behavioral difference."""
    dependencies = factory(BACKUP_HORIZON, N_EPISODES, LEARNING_RATE_START)
    assert dependencies.environment.informer().reward_move() == pytest.approx(-1e-2)
    assert dependencies.environment.informer().reward_move() != pytest.approx(DEFAULT_REWARD_MOVE)


@pytest.mark.parametrize("factory", [learn_policy_splitting_after_epis, learn_policy_splitting_during_epis])
def test_learn_variants_still_permit_the_same_set_of_actions_as_the_default(factory):
    """Order differs ([N,S,E] vs. the default [N,E,S]) but the SET of
    legal actions must be identical."""
    dependencies = factory(BACKUP_HORIZON, N_EPISODES, LEARNING_RATE_START)
    valid_actions = set(dependencies.environment.informer().get_valid_actions())
    assert valid_actions == {ActionGrid.N, ActionGrid.E, ActionGrid.S}


@pytest.mark.parametrize("factory", [learn_policy_splitting_after_epis, learn_policy_splitting_during_epis])
def test_learn_variants_use_gamma_one_and_a_100_step_cap(factory):
    dependencies = factory(BACKUP_HORIZON, N_EPISODES, LEARNING_RATE_START)
    assert dependencies.trainer_parameters.gamma == pytest.approx(1.0)
    assert dependencies.trainer_parameters.n_steps_max == 100


@pytest.mark.parametrize("factory", [learn_policy_splitting_after_epis, learn_policy_splitting_during_epis])
def test_learn_variants_honor_the_supplied_learning_rate_start(factory):
    dependencies = factory(BACKUP_HORIZON, N_EPISODES, LEARNING_RATE_START)
    assert dependencies.trainer_parameters.learning_rate_start_and_end[0] == pytest.approx(LEARNING_RATE_START)


def test_optimal_and_random_policy_dependencies_each_get_their_own_fresh_agent():
    dep_optimal = given_optimal_policy_splitting(BACKUP_HORIZON, N_EPISODES, LEARNING_RATE_START)
    dep_random = given_random_policy_splitting(BACKUP_HORIZON, N_EPISODES, LEARNING_RATE_START)
    assert dep_optimal.agent is not dep_random.agent
