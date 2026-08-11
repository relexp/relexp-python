"""Tests for ``domain.trainers.state_predictor.TrainerStatePredictor``.

Java reference: chapters.ch6.domain.trainers.state_predictor.TrainerStatePredictor
(C:\\JavaCode\\relexp-java\\src\\main\\java\\chapters\\ch6\\domain\\trainers\\state_predictor\\TrainerStatePredictor.java)
Java test: TestTrainerStatePredictor.java

STATE PREDICTION, not control (ch6-analysis.md section 1): fits
state-action values toward the n-step return under a FIXED exploring
policy, to demonstrate that a larger backup horizon reduces bias/variance
of the estimate -- NOT to learn a better policy. Uses
``givenOptimalPolicySplitting`` (the fixed rule-based, non-learning
best-action agent), same as ``test_episode_generator.py`` and
``test_multi_step_memory_updater.py``.

Java per-episode algorithm (for reference):

    experiences = EpisodeGeneratorGrid.generate(PROB_RANDOM)   # PROB_RANDOM = 0.1,
                                                                  # a LOCAL CONSTANT --
                                                                  # NOT the dependencies'
                                                                  # own decaying
                                                                  # probRandomAction
                                                                  # schedule (preserved
                                                                  # exactly per
                                                                  # ch6-analysis.md
                                                                  # section 6)
    msResults = MultiStepResultsGeneratorGrid.generate(experiences)
    for j in range(len(experiences)):
        agent.fit(msResults[j], learning_rate)   # every step, NO first-visit gating
                                                    # (state prediction fits every visit)

Java's ``train()`` no-arg overload (used by this test) drives the loop
with the no-op ``AnimationGridMsEmpty`` default -- per ch6-analysis.md
section 2/9, the Python translation may simply give ``train()`` no
animation parameter at all, since no current ch6 runner/test supplies a
real animation.

Ported literally from TestTrainerStatePredictor.java, including the exact
tolerance (0.3, looser than the control trainers' 0.1 -- state prediction
under a fixed, less-optimized exploring policy converges less tightly)
and the relative "horizon 3 predicts closer to 1.0 than horizon 1"
comparison (stochastic-policy-dependent but reliable at this
tolerance/episode budget, per ch6-analysis.md section 7 -- do not tighten).
"""
import dataclasses

import pytest

from src.chapters.ch6.domain.trainers.state_predictor import TrainerStatePredictor
from src.chapters.ch6.implem.factory.trainer_dependencies_factory_splitting import (
    given_optimal_policy_splitting,
)
from src.core.gridrl.state_grid import StateGrid

N_EPISODES = 1000
LEARNING_RATE_START = 0.1
TOL = 0.3


def _defined_trainer(n_steps_horizon):
    dependencies = given_optimal_policy_splitting(n_steps_horizon, N_EPISODES, LEARNING_RATE_START)
    return TrainerStatePredictor.of(dependencies)


@pytest.fixture
def trainer_hor1():
    return _defined_trainer(1)


@pytest.fixture
def trainer_hor3():
    return _defined_trainer(3)


def test_horizon_1_predicts_state_values_close_to_the_true_goal_value(trainer_hor1):
    trainer_hor1.train()
    agent = trainer_hor1.get_dependencies().agent
    value01 = agent.read(StateGrid.of(0, 1))
    value22 = agent.read(StateGrid.of(2, 2))
    assert value01 == pytest.approx(1.0, abs=TOL)
    assert value22 == pytest.approx(1.0, abs=TOL)


def test_horizon_3_predicts_closer_to_the_true_value_than_horizon_1(trainer_hor1, trainer_hor3):
    """The chapter's headline bias/variance point: a longer backup
    horizon must yield a state-value estimate strictly closer to the true
    value (1.0) than a shorter one, within the same episode budget."""
    trainer_hor1.train()
    trainer_hor3.train()
    agent1 = trainer_hor1.get_dependencies().agent
    agent3 = trainer_hor3.get_dependencies().agent
    value_hor1 = agent1.read(StateGrid.of(0, 1))
    value_hor3 = agent3.read(StateGrid.of(0, 1))
    error_hor1 = abs(1 - value_hor1)
    error_hor3 = abs(1 - value_hor3)
    assert error_hor3 < error_hor1


def test_state_predictor_does_not_mutate_the_dependencies_object_identity(trainer_hor1):
    """``get_dependencies()`` must keep returning the SAME dependencies
    object the trainer was constructed with (so callers -- e.g. plotting
    code -- can read the trained agent off of it after ``train()``)."""
    dependencies_before = trainer_hor1.get_dependencies()
    trainer_hor1.train()
    assert trainer_hor1.get_dependencies() is dependencies_before


class _ProbRandomSpyAgent:
    """Wraps a real AgentGridMultiStepI, recording every ``prob_random``
    value it is called with, so the fixed-vs-decaying exploration-rate
    question can be answered directly rather than statistically."""

    def __init__(self, real_agent):
        self._real = real_agent
        self.prob_random_calls: list[float] = []

    def get_memory(self):
        return self._real.get_memory()

    def choose_action(self, s, prob_random):
        self.prob_random_calls.append(prob_random)
        return self._real.choose_action(s, prob_random)

    def choose_action_no_exploration(self, s):
        return self._real.choose_action_no_exploration(s)

    def fit(self, ms, learning_rate):
        return self._real.fit(ms, learning_rate)

    def calculate_value_target(self, ms):
        return self._real.calculate_value_target(ms)

    def read(self, *args):
        return self._real.read(*args)


def test_fixed_exploration_rate_is_used_regardless_of_the_configured_decaying_schedule():
    """ch6-analysis.md section 6: TrainerStatePredictor uses a fixed local
    PROB_RANDOM=0.1 for exploration, NOT the dependencies' own decaying
    prob_random_action schedule (``dependencies.calc_prob_random_action``).
    Swap in a spy agent that records every ``prob_random`` value
    ``choose_action`` is called with across many episodes (early through
    late in training, where the configured schedule would have decayed
    well below 0.1) and confirm EVERY call used exactly 0.1 -- not a
    smaller, decayed value."""
    base_dependencies = given_optimal_policy_splitting(1, 30, LEARNING_RATE_START)
    spy_agent = _ProbRandomSpyAgent(base_dependencies.agent)
    dependencies = dataclasses.replace(base_dependencies, agent=spy_agent)

    # Sanity check: this problem's schedule really does decay well below 0.1
    # by the last episode, so a wrongly-wired predictor would be observably
    # different from a correctly fixed-rate one.
    last_index = dependencies.trainer_parameters.n_episodes - 1
    assert dependencies.calc_prob_random_action(last_index) < 0.1

    trainer = TrainerStatePredictor.of(dependencies)
    trainer.train()

    assert len(spy_agent.prob_random_calls) > 0
    assert all(p == pytest.approx(0.1) for p in spy_agent.prob_random_calls)
