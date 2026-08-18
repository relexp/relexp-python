"""Tests for chapters.ch13's ``EnvironmentJumper`` -- the discrete
"climb while moving forward" scenario's step function.

Java reference: ``chapters.ch13.implem.jumper.EnvironmentJumper``
(C:\\JavaCode\\relexp-java\\src\\main\\java\\chapters\\ch13\\implem\\jumper\\EnvironmentJumper.java).

Terminal condition: ``newState.x_pos == max_pos`` (reached the far end)
OR ``is_fail`` (chose "no move" while airborne, i.e. height > 0). Reward
is coin-reward-or-not PLUS a fail penalty, ADDITIVELY combined (not
mutually exclusive) -- a fail step CAN coincide with landing on a coin
square.

Assumed API: ``EnvironmentJumper.of(parameters) -> EnvironmentJumper``,
``environment.step(state, action) -> StepReturn`` (plain dataclass with
``state_new``, ``is_terminal``, ``is_fail``, ``reward`` attributes),
``StateJumper.of_height(height)``, ``StateJumper.zero_height()``,
``StateJumper.of(height, x_pos)``.
"""
import pytest

from src.chapters.ch13.factory.jumper.jumper_parameters_factory import produce
from src.chapters.ch13.implem.jumper.action_jumper import ActionJumper
from src.chapters.ch13.implem.jumper.environment_jumper import EnvironmentJumper
from src.chapters.ch13.implem.jumper.state_jumper import StateJumper


@pytest.fixture
def environment_and_parameters():
    parameters = produce()
    environment = EnvironmentJumper.of(parameters)
    return environment, parameters


def test_up_action_increases_height(environment_and_parameters):
    environment, parameters = environment_and_parameters
    state = StateJumper.of_height(0)
    result = environment.step(state, ActionJumper.UP)

    assert result.state_new.height == 1
    assert result.is_fail is False
    assert result.is_terminal is False
    assert result.reward == pytest.approx(parameters.reward_coin)


def test_neutral_action_while_airborne_is_fail_and_terminal(environment_and_parameters):
    environment, parameters = environment_and_parameters
    state = StateJumper.of_height(1)
    result = environment.step(state, ActionJumper.N)

    assert result.state_new.height == 1
    assert result.is_fail is True
    assert result.is_terminal is True
    # additive combination: coin reward (1,1 is a coin cell) PLUS fail penalty
    assert result.reward == pytest.approx(parameters.reward_coin + parameters.reward_fail)


def test_neutral_action_from_height_zero_is_not_a_fail(environment_and_parameters):
    """Ground-level special case: once at height 0 past x=0, the
    environment ignores the action and just walks forward at height 0 --
    this is NOT itself a fail condition (only height>0 + action=N is)."""
    environment, parameters = environment_and_parameters
    state = StateJumper.zero_height()
    result = environment.step(state, ActionJumper.N)

    assert result.state_new.height == 0
    assert result.is_fail is False
    assert result.is_terminal is False
    assert result.reward != pytest.approx(parameters.reward_fail)


def test_up_action_at_max_height_reaching_max_pos_is_terminal_not_fail(environment_and_parameters):
    environment, parameters = environment_and_parameters
    state = StateJumper.of(parameters.max_height - 1, parameters.max_height - 1)
    result = environment.step(state, ActionJumper.UP)

    assert result.state_new.height == parameters.max_height
    assert result.is_fail is False
    assert result.is_terminal is True
    assert result.reward == pytest.approx(parameters.reward_coin)


def test_state_is_the_post_transition_state_used_for_reward_lookup(environment_and_parameters):
    """RL-correctness guard (ch13-analysis.md section 6): coin-reward
    membership is checked against the NEW state, not the old one."""
    environment, parameters = environment_and_parameters
    # (0,0) -> up -> (1,1), a coin cell; a second 'up' -> (2,2), also a coin cell.
    state = StateJumper.zero_height()
    result_1 = environment.step(state, ActionJumper.UP)
    result_2 = environment.step(result_1.state_new, ActionJumper.UP)
    assert result_2.state_new.height == 2
    assert result_2.reward == pytest.approx(parameters.reward_coin)
