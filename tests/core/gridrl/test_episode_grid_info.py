"""Tests for the new ``core.gridrl.EpisodeGridInfo``.

Java reference: core.gridrl.EpisodeGridInfo
(C:\\JavaCode\\relexp-java\\src\\main\\java\\core\\gridrl\\EpisodeGridInfo.java)

    of(experiences)
    nExperiences() = experiences.size()
    rewards()      = experiences.stream().map(Experience::reward).toList()
    sumRewards()   = ListUtil.sumList(rewards())
    nSteps()       = experiences.size()   // same as nExperiences()

A tiny helper used internally by ``ProgressMeasuresExtractorGrid`` (see
tests/core/plotting_rl/progress_plotting/test_progress_measures_extractor_grid.py)
to summarize one episode's accumulated experiences. No direct Java test
exists; added per this agent's spec ("episode reset... parameter
handling").
"""
import pytest

from src.core.gridrl.action_grid import ActionGrid
from src.core.gridrl.episode_grid_info import EpisodeGridInfo
from src.core.gridrl.experience_grid import ExperienceGrid
from src.core.gridrl.state_grid import StateGrid
from src.core.gridrl.step_return_grid import StepReturnGrid


def _experience(x, reward):
    sr = StepReturnGrid.of_not_terminal(StateGrid.of(x + 1, 0), reward=reward)
    return ExperienceGrid.of_sars(StateGrid.of(x, 0), ActionGrid.E, sr)


def test_empty_episode_has_zero_experiences_and_zero_reward_sum():
    info = EpisodeGridInfo.of([])
    assert info.n_experiences() == 0
    assert info.n_steps() == 0
    assert info.rewards() == []
    assert info.sum_rewards() == pytest.approx(0.0)


def test_n_experiences_and_n_steps_both_equal_the_experience_count():
    experiences = [_experience(0, -1.0), _experience(1, -1.0), _experience(2, -1.0)]
    info = EpisodeGridInfo.of(experiences)
    assert info.n_experiences() == 3
    assert info.n_steps() == 3


def test_rewards_returns_the_per_experience_rewards_in_order():
    experiences = [_experience(0, -1.0), _experience(1, 10.0), _experience(2, -100.0)]
    info = EpisodeGridInfo.of(experiences)
    assert info.rewards() == pytest.approx([-1.0, 10.0, -100.0])


def test_sum_rewards_is_the_total_of_all_experience_rewards():
    experiences = [_experience(0, -1.0), _experience(1, -1.0), _experience(2, 10.0)]
    info = EpisodeGridInfo.of(experiences)
    assert info.sum_rewards() == pytest.approx(8.0)
