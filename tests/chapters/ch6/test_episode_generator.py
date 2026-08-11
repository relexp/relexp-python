"""Tests for ``domain.trainer_dep.episode_generator.EpisodeGeneratorGrid``.

Java reference: chapters.ch6.domain.trainer_dep.episode_generator.EpisodeGeneratorGrid
(C:\\JavaCode\\relexp-java\\src\\main\\java\\chapters\\ch6\\domain\\trainer_dep\\episode_generator\\EpisodeGeneratorGrid.java)
Java test: TestEpisodeGenerator.java

Java's loop (ch6-analysis.md section 2):

    state = start_state
    action = agent.chooseAction(state, probRandom)
    counter = Counter.ofMaxCount(nStepsMax)     # FRESH, local counter -- NOT
                                                  # dependencies' shared stepCounter
    do:
        sr = environment.step(state, action)
        stateAfterStep = sr.sNext()
        actionNext = agent.chooseAction(stateAfterStep, probRandom)
        experiences.add(ExperienceGrid.ofSarsa(state, action, sr, actionNext))
        action = actionNext
        state = stateAfterStep                   # <-- next iteration's `state` MUST be
        isTerminal = sr.isTerminal()              #     sr.sNext(), never the pre-step state
        counter.increase()
    while (!isTerminal && counter.isNotExceeded())
    return experiences

Per ch6-analysis.md section 6/10, a Python translation MAY use a single
consistent step-counter pattern across both EpisodeGeneratorGrid and the
during-episode path's ExperienceListCreator (e.g. always a fresh local
counter) as a deliberate simplification, as long as ``n_steps_max`` and
the reset-per-episode bound are preserved -- this file only pins the
OBSERVABLE bound (episode never exceeds ``n_steps_max`` steps), not which
counter object is used internally.

Ported literally from TestEpisodeGenerator.java (fixed rule-based policy
via ``givenOptimalPolicySplitting``, forced fully-random action selection
via ``probRandom=1.0`` so the episode explores rather than following the
deterministic best-action policy), plus additional tests for the
next-state-not-current-state and step-cap correctness this agent's spec
calls out explicitly.
"""
import pytest

from src.chapters.ch6.domain.trainer_dep.episode_generator import EpisodeGeneratorGrid
from src.chapters.ch6.implem.factory.trainer_dependencies_factory_splitting import (
    given_optimal_policy_splitting,
)

TOL = 0.01
ALWAYS_RANDOM = 1.0


@pytest.fixture
def episode_generator():
    dependencies = given_optimal_policy_splitting(1, 10_000, 0.1)
    return EpisodeGeneratorGrid.of(dependencies)


def test_generated_episode_has_at_least_one_step(episode_generator):
    exp_list = episode_generator.generate(ALWAYS_RANDOM)
    assert len(exp_list) > 0


def test_generated_episode_ends_in_a_transition_to_terminal(episode_generator):
    exp_list = episode_generator.generate(ALWAYS_RANDOM)
    assert exp_list[-1].is_transition_to_terminal() is True


def test_generated_episode_sum_of_rewards_is_one_of_the_two_possible_goal_rewards(episode_generator):
    """The splitting path has exactly two goal states, paying 0 and 1
    (ch6-analysis.md section 2/4) -- with no per-step move penalty for
    the optimal-policy dependencies (default rewardMove=0), the episode's
    total reward must land on one of exactly these two values."""
    exp_list = episode_generator.generate(ALWAYS_RANDOM)
    sum_rewards = sum(e.reward() for e in exp_list)
    assert sum_rewards == pytest.approx(0.0, abs=TOL) or sum_rewards == pytest.approx(1.0, abs=TOL)


def test_each_experiences_state_is_the_previous_experiences_next_state():
    """The classic current-vs-next-state translation bug: if the loop
    mistakenly re-drove itself from the pre-step ``state`` instead of
    ``sr.s_next``, consecutive experiences would NOT chain
    ``exp[i+1].state == exp[i].state_next()``. Uses a fresh, small-step-cap
    dependency so a buggy stuck-in-place loop would still terminate
    (rather than exhausting the step cap while silently repeating one
    state) and the chain is easy to check exhaustively."""
    dependencies = given_optimal_policy_splitting(1, 10_000, 0.1)
    generator = EpisodeGeneratorGrid.of(dependencies)
    exp_list = generator.generate(ALWAYS_RANDOM)
    assert len(exp_list) > 1
    for previous, current in zip(exp_list, exp_list[1:]):
        assert current.state == previous.state_next()


def test_episode_length_never_exceeds_the_configured_step_cap():
    """``n_steps_max`` comes from the factory's fixed trainer-parameters
    constant (100), not from ``n_episodes`` -- generate several episodes
    under fully-random exploration (worst case for hitting the cap) and
    confirm none of them ever exceed it."""
    dependencies = given_optimal_policy_splitting(1, 100, 0.1)
    generator = EpisodeGeneratorGrid.of(dependencies)
    n_steps_max = dependencies.trainer_parameters.n_steps_max
    for _ in range(20):
        exp_list = generator.generate(ALWAYS_RANDOM)
        assert len(exp_list) <= n_steps_max


def test_every_experience_carries_a_present_action_next():
    """EpisodeGeneratorGrid always builds Sarsa experiences (``of_sarsa``,
    never ``of_sars``) -- action_next must never be missing."""
    dependencies = given_optimal_policy_splitting(1, 10_000, 0.1)
    generator = EpisodeGeneratorGrid.of(dependencies)
    exp_list = generator.generate(ALWAYS_RANDOM)
    assert all(e.action_next is not None for e in exp_list)
