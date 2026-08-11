"""Tests for ``domain.trainer_dep.multi_step_results_generator.MultiStepResultsGeneratorGrid``.

Java reference: chapters.ch6.domain.trainer_dep.result_generator.MultiStepResultsGeneratorGrid
(C:\\JavaCode\\relexp-java\\src\\main\\java\\chapters\\ch6\\domain\\trainer_dep\\result_generator\\MultiStepResultsGeneratorGrid.java)
Java test: TestMultiStepResultsGeneratorGrid.java

Ported near-literally. Java asserts against the generator's ``.size()``/
``.resultAtStep(i)`` wrapper -- since ch6-analysis.md section 9 notes the
Python translation may simplify ``MultiStepResultsGrid`` down to a plain
``list[MultiStepResultGrid]`` (the wrapper adds nothing beyond ``size()``/
``resultAtStep(i)``/``__repr__``, which plain ``len()``/indexing already
provide), these tests use ``len(...)``/``[...]`` so they pass whether the
production code returns a bare list or a thin list-like wrapper.

Uses the SAME fixed-policy dependencies
(``TrainerDependenciesFactorySplitting.givenOptimalPolicySplitting``) as
``test_episode_generator.py`` and ``test_multi_step_memory_updater.py``.
"""
import pytest

from src.chapters.ch6.domain.trainer_dep.episode_generator import EpisodeGeneratorGrid
from src.chapters.ch6.domain.trainer_dep.multi_step_results_generator import (
    MultiStepResultsGeneratorGrid,
)
from src.chapters.ch6.implem.factory.trainer_dependencies_factory_splitting import (
    given_optimal_policy_splitting,
)

LEARNING_RATE_START = 0.9
N_EPISODES = 10_000
ALWAYS_RANDOM = 1.0


@pytest.fixture
def generators_horizon_1():
    dependencies = given_optimal_policy_splitting(1, N_EPISODES, LEARNING_RATE_START)
    return (EpisodeGeneratorGrid.of(dependencies), MultiStepResultsGeneratorGrid.of(dependencies))


@pytest.fixture
def generators_horizon_5():
    dependencies = given_optimal_policy_splitting(5, N_EPISODES, LEARNING_RATE_START)
    return (EpisodeGeneratorGrid.of(dependencies), MultiStepResultsGeneratorGrid.of(dependencies))


def test_horizon_1_result_count_matches_experience_count(generators_horizon_1):
    episode_generator, msr_generator = generators_horizon_1
    exp_list = episode_generator.generate(ALWAYS_RANDOM)
    msr = msr_generator.generate(exp_list)
    assert len(msr) == len(exp_list)


def test_horizon_1_second_to_last_result_has_a_present_state_future(generators_horizon_1):
    """At horizon 1, the second-to-last step still has a valid next state
    one step ahead within the episode; only the very last step's future
    falls outside the episode."""
    episode_generator, msr_generator = generators_horizon_1
    exp_list = episode_generator.generate(ALWAYS_RANDOM)
    msr = msr_generator.generate(exp_list)
    result_1_from_end = msr[len(msr) - 2]
    result_end = msr[len(msr) - 1]
    assert result_1_from_end.is_state_future_present() is True
    assert result_end.is_state_future_present() is False


def test_horizon_5_result_count_matches_experience_count(generators_horizon_5):
    episode_generator, msr_generator = generators_horizon_5
    exp_list = episode_generator.generate(ALWAYS_RANDOM)
    msr = msr_generator.generate(exp_list)
    assert len(msr) == len(exp_list)


def test_horizon_5_both_tail_results_have_absent_state_future_and_equal_sum_rewards(generators_horizon_5):
    """At horizon 5 (large relative to the short splitting-path episode),
    BOTH the second-to-last and the last result fall outside the horizon
    (unlike horizon 1, where only the last one does) -- and since no
    bootstrap term differs between them near the tail, their sum_rewards
    must be numerically equal. A regression pin on the concrete
    splitting-path episode length under the optimal policy, not a law to
    re-derive from first principles."""
    episode_generator, msr_generator = generators_horizon_5
    exp_list = episode_generator.generate(ALWAYS_RANDOM)
    msr = msr_generator.generate(exp_list)
    result_1_from_end = msr[len(msr) - 2]
    result_end = msr[len(msr) - 1]
    assert result_1_from_end.is_state_future_present() is False
    assert result_end.is_state_future_present() is False
    assert result_end.sum_rewards == pytest.approx(result_1_from_end.sum_rewards)
