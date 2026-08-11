"""Tests for ``domain.trainers.during_episode.TrainerStateActionControlDuringEpisode``,
trained on the splitting-path environment.

Java reference: chapters.ch6.domain.trainers.during_episode.TrainerStateActionControlDuringEpisode
(C:\\JavaCode\\relexp-java\\src\\main\\java\\chapters\\ch6\\domain\\trainers\\during_episode\\TrainerStateActionControlDuringEpisode.java)
Java test: TestTrainerStateActionControlDuringEpisodeSplitting.java

Ported literally, including the exact tolerance (0.1) and the relative
"horizon 3 converges closer than horizon 1" comparison, which is
stochastic-policy-dependent (unseeded randomness in
``ActionSelectorGrid.choose_action_epsilon_greedy``) but reliable at this
tolerance/episode budget, per ch6-analysis.md section 7 -- do not tighten
either.

DURING-episode timing (ch6-analysis.md section 6, the chapter's central
comparison against test_trainer_state_action_control_after_episode_splitting.py):
updates fire as soon as ``tau = step_count - backup_horizon >= 0``,
immediately, using online-accumulated Q-values at that moment, with NO
first-visit gating at all (every tau in range is updated unconditionally,
unlike the after-episode trainer's explicit first-visit check).
"""
import pytest

from src.chapters.ch6.domain.trainers.during_episode import TrainerStateActionControlDuringEpisode
from src.chapters.ch6.implem.factory.trainer_dependencies_factory_splitting import (
    learn_policy_splitting_during_epis,
)
from src.core.gridrl.action_grid import ActionGrid
from src.core.gridrl.state_grid import StateGrid
from src.core.plotting_rl.progress_plotting.progress_measure_enum import ProgressMeasureEnum

N_EPISODES = 1000
LEARNING_RATE_START = 0.1
TOL = 0.1


def _defined_trainer(n_steps_horizon):
    dependencies = learn_policy_splitting_during_epis(n_steps_horizon, N_EPISODES, LEARNING_RATE_START)
    return TrainerStateActionControlDuringEpisode.of(dependencies)


@pytest.fixture(scope="module")
def trainer_hor1():
    trainer = _defined_trainer(1)
    trainer.train()
    return trainer


@pytest.fixture(scope="module")
def trainer_hor3():
    trainer = _defined_trainer(3)
    trainer.train()
    return trainer


def _assert_values(agent):
    assert agent.read(StateGrid.of(0, 1)) == pytest.approx(1.0, abs=TOL)
    assert agent.read(StateGrid.of(2, 1)) == pytest.approx(1.0, abs=TOL)
    assert agent.read(StateGrid.of(2, 1)) == pytest.approx(1.0, abs=TOL)  # Java's "value41" also reads (2,1)
    assert agent.read(StateGrid.of(4, 0)) == pytest.approx(0.0, abs=TOL)
    assert agent.read(StateGrid.of(3, 0)) == pytest.approx(0.0, abs=TOL)


def _assert_state_action_values(agent):
    s01 = StateGrid.of(0, 1)
    s32 = StateGrid.of(3, 2)
    assert agent.read(s01, ActionGrid.E) > agent.read(s01, ActionGrid.N)
    assert agent.read(s32, ActionGrid.E) > agent.read(s32, ActionGrid.N)


def test_horizon_1_learned_state_values(trainer_hor1):
    _assert_values(trainer_hor1.get_dependencies().agent)


def test_horizon_1_learned_state_action_ordering(trainer_hor1):
    _assert_state_action_values(trainer_hor1.get_dependencies().agent)


def test_horizon_3_learned_state_values(trainer_hor3):
    _assert_values(trainer_hor3.get_dependencies().agent)


def test_horizon_3_learned_state_action_ordering(trainer_hor3):
    _assert_state_action_values(trainer_hor3.get_dependencies().agent)


def test_horizon_3_converges_closer_to_the_true_value_than_horizon_1(trainer_hor1, trainer_hor3):
    agent1 = trainer_hor1.get_dependencies().agent
    agent3 = trainer_hor3.get_dependencies().agent
    value_hor1 = agent1.read(StateGrid.of(0, 1))
    value_hor3 = agent3.read(StateGrid.of(0, 1))
    error_hor1 = abs(1 - value_hor1)
    error_hor3 = abs(1 - value_hor3)
    assert error_hor3 < error_hor1


def test_recorder_has_exactly_one_progress_measures_entry_per_episode(trainer_hor1):
    assert len(trainer_hor1.recorder.measures_list) == N_EPISODES


def test_td_best_action_is_hard_coded_to_zero_for_the_during_episode_trainer(trainer_hor1):
    """ch6-analysis.md section 8: ProgressMeasuresExtractorDuring hard-codes
    tdBestAction=0.0 (never actually computed) for this trainer, unlike
    the after-episode trainer's genuine td_best_action -- a precise,
    directly-testable pin distinguishing the two trainers' recorded
    progress measures."""
    td_best_action = trainer_hor1.recorder.trajectory(ProgressMeasureEnum.TD_BEST_ACTION)
    assert len(td_best_action) == N_EPISODES
    assert all(v == pytest.approx(0.0) for v in td_best_action)


def test_td_error_is_populated_with_non_negative_values(trainer_hor1):
    """ProgressMeasuresExtractorDuring's TD_ERROR is recomputed
    independently via ReturnCalculator AFTER the online updates already
    happened (so it may be non-zero even for well-converged Q-values,
    since it reflects staleness at recording time) -- just confirm it is
    populated and non-negative, not any particular magnitude."""
    td_error = trainer_hor1.recorder.trajectory(ProgressMeasureEnum.TD_ERROR)
    assert len(td_error) == N_EPISODES
    assert all(v >= 0.0 for v in td_error)
