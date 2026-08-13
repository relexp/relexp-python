"""Tests for the new ``chapters.ch8.domain.environment.EnvironmentParking``.

Java reference: chapters.ch8.domain.environment.core.EnvironmentParking
(C:\\JavaCode\\relexp-java\\src\\main\\java\\chapters\\ch8\\domain\\environment\\core\\EnvironmentParking.java),
translated from TestEnvironmentParking.java
(C:\\JavaCode\\relexp-java\\src\\test\\java\\chapters\\ch8\\TestEnvironmentParking.java).

Preserves Java's stochastic-membership testing style (100-iteration
"does the set of observed outcomes contain X" checks) rather than exact
values, since arrival/departure/fee are all randomized -- this matches
ch8-analysis.md section 7's explicit guidance to port these as
"legitimate, flaky-but-reliable stochastic tests" with the same iteration
count, not to fabricate seeded determinism Java itself doesn't have.

Additional tests beyond the direct Java translation (ch8-analysis.md
section 6, points 4-5 -- the two most translation-error-prone details in
the whole environment):

* ``test_is_terminal_uses_the_pre_transition_states_step_count`` --
  ``isTerminal`` must be computed from the state PASSED INTO ``step()``,
  not the resulting new state. Using the new state instead would shift
  the terminal boundary by one step and silently break the
  ``max_steps + 1`` total-step-count off-by-one that
  ``test_trainer_parking.py`` depends on.
* ``test_reward_uses_the_fee_attached_to_the_pre_transition_state`` --
  the reward for an accepted park uses ``state.fee()`` (the fee decided
  when THIS customer arrived, at a previous step), never the freshly
  redrawn fee for whichever customer arrives next. Deterministic because
  ``prob_arriving=0`` forces ``fee`` to stick at the pre-transition
  state's value with certainty (Java: "the fee 'sticks' at the current
  value on non-arrival steps").
"""
import dataclasses

import pytest

from src.chapters.ch8.domain.environment.action_parking import ActionParking
from src.chapters.ch8.domain.environment.environment_parking import EnvironmentParking
from src.chapters.ch8.domain.environment.fee_enum import FeeEnum
from src.chapters.ch8.domain.environment.state_parking import StateParking
from src.chapters.ch8.factory import parking_parameters_factory

N_STEPS = 100


@pytest.fixture
def parameters():
    return parking_parameters_factory.for_test()


@pytest.fixture
def environment(parameters):
    return EnvironmentParking.of(parameters)


def _n_occupied_after_many_steps(environment, state, action=ActionParking.ACCEPT):
    seen = set()
    for _ in range(N_STEPS):
        result = environment.step(state, action)
        seen.add(result.state_new.n_occupied)
    return seen


def test_step_arriving_and_parking_accepted(environment, parameters):
    fee = FeeEnum.NotCharging
    state = StateParking.of(0, fee, 0)
    possible_rewards = {0.0, fee.fee_value(parameters)}
    result = environment.step(state, ActionParking.ACCEPT)

    assert result.state_new.n_occupied >= 0
    assert result.state_new.fee in FeeEnum.all_fees()
    assert result.state_new.n_steps == 1
    assert result.reward in possible_rewards


def test_step_arriving_and_parking_rejected(environment, parameters):
    fee = FeeEnum.NotCharging
    state = StateParking.of(0, fee, 0)
    result = environment.step(state, ActionParking.REJECT)

    assert result.is_park is False
    assert result.state_new.n_occupied == 0
    assert result.state_new.fee in FeeEnum.all_fees()
    assert result.state_new.n_steps == 1
    assert result.reward == pytest.approx(0.0)


def test_given_all_occupied_when_step_accepted_then_maybe_fewer_occupied(environment, parameters):
    fee = FeeEnum.NotCharging
    state = StateParking.of(parameters.n_spots, fee, 0)
    possible_n_occupied = {parameters.n_spots, parameters.n_spots - 1}
    result = environment.step(state, ActionParking.ACCEPT)

    assert result.is_park is False
    assert result.state_new.n_occupied in possible_n_occupied
    assert result.state_new.fee in FeeEnum.all_fees()
    assert result.state_new.n_steps == 1
    assert result.reward == pytest.approx(0.0)


def test_given_three_occupied_when_stepping_many_times_accepted_then_sometimes_fewer_and_sometimes_more(environment):
    n_avail_start = 3
    state = StateParking.of(n_avail_start, FeeEnum.NotCharging, 0)
    seen = _n_occupied_after_many_steps(environment, state)
    assert n_avail_start - 1 in seen
    assert n_avail_start in seen
    assert n_avail_start + 1 in seen


def test_given_zero_occupied_when_stepping_many_times_accepted_then_sometimes_more_occupied(environment):
    n_avail_start = 0
    state = StateParking.of(n_avail_start, FeeEnum.NotCharging, 0)
    seen = _n_occupied_after_many_steps(environment, state)
    assert (n_avail_start - 1) not in seen
    assert n_avail_start in seen
    assert n_avail_start + 1 in seen


def test_given_full_occupied_when_stepping_many_times_accepted_then_sometimes_fewer_occupied(environment, parameters):
    n_avail_start = parameters.n_spots
    state = StateParking.of(n_avail_start, FeeEnum.NotCharging, 0)
    seen = _n_occupied_after_many_steps(environment, state)
    assert n_avail_start - 1 in seen
    assert n_avail_start in seen
    assert (n_avail_start + 1) not in seen


def test_given_zero_occupied_when_stepping_many_times_accepted_then_ends_up_at_or_near_full(parameters):
    n_avail_start = 0
    state = StateParking.of(n_avail_start, FeeEnum.NotCharging, 0)
    possible_end_n_occupied = {parameters.n_spots, parameters.n_spots - 1}
    env = EnvironmentParking.of(dataclasses.replace(parameters, prob_departing=0.01))
    for _ in range(N_STEPS):
        result = env.step(state, ActionParking.ACCEPT)
        state = result.state_new
    assert state.n_occupied in possible_end_n_occupied


# ---------------------------------------------------------------------------
# n_steps increments by exactly 1
# ---------------------------------------------------------------------------


def test_n_steps_increments_by_exactly_one(environment):
    state = StateParking.of(0, FeeEnum.NotCharging, 7)
    result = environment.step(state, ActionParking.ACCEPT)
    assert result.state_new.n_steps == 8


# ---------------------------------------------------------------------------
# Additional: pre-transition-state semantics (ch8-analysis.md section 6)
# ---------------------------------------------------------------------------


def test_is_terminal_uses_the_pre_transition_states_step_count(parameters):
    env = EnvironmentParking.of(dataclasses.replace(parameters, max_steps=5, prob_arriving=0.0, prob_departing=0.0))

    below = StateParking.of(0, FeeEnum.NotCharging, 4)
    assert env.step(below, ActionParking.ACCEPT).is_terminal is False

    at_boundary = StateParking.of(0, FeeEnum.NotCharging, 5)
    assert env.step(at_boundary, ActionParking.ACCEPT).is_terminal is True

    above = StateParking.of(0, FeeEnum.NotCharging, 6)
    assert env.step(above, ActionParking.ACCEPT).is_terminal is True


def test_reward_uses_the_fee_attached_to_the_pre_transition_state(parameters):
    """prob_arriving=1.0 and a huge n_spots -> is_park is always True, so
    the reward each step must equal the FIXED pre-transition state's fee
    value every time, even though the environment redraws a fresh
    (random) fee for state_new on every call. A translation that
    accidentally reads the newly-drawn fee instead of the pre-transition
    one would intermittently observe the WRONG reward (fee_charging
    instead of fee_no_charging, or vice versa) since state_new.fee is
    independently randomized each call."""
    p = dataclasses.replace(parameters, prob_arriving=1.0, n_spots=1_000)
    env = EnvironmentParking.of(p)
    state = StateParking.of(0, FeeEnum.NotCharging, 0)  # kept fixed across iterations on purpose
    expected_reward = FeeEnum.NotCharging.fee_value(p)
    for _ in range(20):
        result = env.step(state, ActionParking.ACCEPT)
        assert result.is_park is True
        assert result.reward == pytest.approx(expected_reward)
