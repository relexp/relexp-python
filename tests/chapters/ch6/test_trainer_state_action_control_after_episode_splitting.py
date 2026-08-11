"""Tests for ``domain.trainers.after_episode.TrainerStateActionControlAfterEpisode``,
trained on the splitting-path environment.

Java reference: chapters.ch6.domain.trainers.after_episode.TrainerStateActionControlAfterEpisode
(C:\\JavaCode\\relexp-java\\src\\main\\java\\chapters\\ch6\\domain\\trainers\\after_episode\\TrainerStateActionControlAfterEpisode.java)

NO Java test exists for this exact pairing (after-episode trainer +
splitting environment) -- Java only has
``TestTrainerStateActionControlDuringEpisodeSplitting`` (the DURING variant)
and an entirely ``@Disabled`` after-episode+TREASURE test. Yet
``RunnerTrainerStateActionControlAfterEpisodeSplitting`` is explicitly
"the recommended starting point" per ``docs/chapter-06.md``
(ch6-analysis.md section 3) -- added directly per this agent's spec
("value updates... Q-value updates... policy behavior") to close this
real coverage gap, mirroring
``test_trainer_state_action_control_during_episode_splitting.py``'s
structure/tolerances/expected values as closely as possible so the two
trainers' converged behavior can be compared directly (the chapter's
central "update timing" comparison, ch6-analysis.md section 6).

Java per-episode algorithm (for reference):

    experiences = EpisodeGeneratorGrid.generate(prob_random)
    msResults = MultiStepResultsGeneratorGrid.generate(experiences)
    for j in range(len(experiences)):
        sa = StateActionGrid(experiences[j].state, experiences[j].action)
        if EpisodeInfo.of(experiences).is_first_visit(sa, j):     # <-- FIRST-VISIT gating,
            dependencies.fit_agent(msResults[j], learning_rate)   #     unlike during-episode

Uses ``learn_policy_splitting_after_epis`` (the same environment/agent
overrides -- small move penalty, learner agent -- as the during-episode
variant's ``learn_policy_splitting_during_epis``, which itself simply adds
a probRandomAction re-set and a rebuilt environment on top of this same
base per ch6-analysis.md section 2).
"""
import pytest

from src.chapters.ch6.domain.trainers.after_episode import TrainerStateActionControlAfterEpisode
from src.chapters.ch6.implem.factory.trainer_dependencies_factory_splitting import (
    learn_policy_splitting_after_epis,
)
from src.core.gridrl.action_grid import ActionGrid
from src.core.gridrl.state_grid import StateGrid
from src.core.plotting_rl.progress_plotting.progress_measure_enum import ProgressMeasureEnum

N_EPISODES = 1000
LEARNING_RATE_START = 0.1
BACKUP_HORIZON = 3
# No Java ground truth exists for this exact (after-episode + splitting)
# pairing (see module docstring), unlike the during-episode counterpart's
# Java-pinned TOL=0.1 on the identical problem/episode budget. Since
# first-visit gating means fewer updates fire per episode than the
# during-episode variant, TOL is deliberately a bit more generous (0.15)
# as an honest reflection of that uncertainty, not to paper over a bug --
# tighten it once the implementation exists and its real convergence is
# observed, but do not widen it further to force a pass.
TOL = 0.15


@pytest.fixture(scope="module")
def trained_trainer():
    dependencies = learn_policy_splitting_after_epis(BACKUP_HORIZON, N_EPISODES, LEARNING_RATE_START)
    trainer = TrainerStateActionControlAfterEpisode.of(dependencies)
    trainer.train()
    return trainer


def test_learned_state_values_approach_the_true_goal_values(trained_trainer):
    agent = trained_trainer.get_dependencies().agent
    assert agent.read(StateGrid.of(0, 1)) == pytest.approx(1.0, abs=TOL)
    assert agent.read(StateGrid.of(2, 1)) == pytest.approx(1.0, abs=TOL)
    assert agent.read(StateGrid.of(4, 0)) == pytest.approx(0.0, abs=TOL)
    assert agent.read(StateGrid.of(3, 0)) == pytest.approx(0.0, abs=TOL)


def test_learned_policy_prefers_east_over_north_on_the_low_reward_side(trained_trainer):
    agent = trained_trainer.get_dependencies().agent
    s01 = StateGrid.of(0, 1)
    s32 = StateGrid.of(3, 2)
    assert agent.read(s01, ActionGrid.E) > agent.read(s01, ActionGrid.N)
    assert agent.read(s32, ActionGrid.E) > agent.read(s32, ActionGrid.N)


def test_recorder_has_exactly_one_progress_measures_entry_per_episode(trained_trainer):
    assert len(trained_trainer.recorder.measures_list) == N_EPISODES


def test_recorder_populates_return_n_steps_and_both_td_error_measures(trained_trainer):
    """Unlike the during-episode trainer (whose td_best_action is
    hard-coded to 0.0, ch6-analysis.md section 8), the after-episode
    trainer's ProgressMeasureExtractorMultiStep computes a genuine average
    |target - Q(s,a)| for TD_ERROR and |target - Q(s,best_action)| for
    TD_BEST_ACTION over every step of the episode -- both must be
    populated, finite, non-negative numbers."""
    returns = trained_trainer.recorder.trajectory(ProgressMeasureEnum.RETURN)
    n_steps = trained_trainer.recorder.trajectory(ProgressMeasureEnum.N_STEPS)
    td_error = trained_trainer.recorder.trajectory(ProgressMeasureEnum.TD_ERROR)
    td_best_action = trained_trainer.recorder.trajectory(ProgressMeasureEnum.TD_BEST_ACTION)
    assert len(returns) == N_EPISODES
    assert len(n_steps) == N_EPISODES
    assert all(n > 0 for n in n_steps)
    assert len(td_error) == N_EPISODES
    assert all(v >= 0.0 for v in td_error)
    assert len(td_best_action) == N_EPISODES
    assert all(v >= 0.0 for v in td_best_action)
