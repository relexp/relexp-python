"""Translated from TestEnvironmentSplittingPath.java
(C:\\JavaCode\\relexp-java\\src\\test\\java\\chapters\\ch3\\TestEnvironmentSplittingPath.java).

Java uses ``@ParameterizedTest @CsvSource`` with a helper record
(``ParamGridTestDecoder``) to decode rows "action, sNextX, sNextY,
reward, isFail, isTerminal". Python translates the CSV rows directly as
``pytest.mark.parametrize`` tuples -- no decoder helper class is needed;
that helper existed only to work around Java's lack of a plain tuple type
usable directly in ``@CsvSource``.

Each parametrized group corresponds to one starting state and enumerates
what each valid action (N, E, S -- W is invalid, see
test_informer_splitting.py::test_is_valid_action_excludes_west, and is
correctly NOT exercised here, matching Java's commented-out "not
possible" rows) does from there. Confirms:

* wall-blocking: stepping into a wall leaves the state UNCHANGED (Java:
  S from (0,1) stays at (0,1) because (0,0) is a wall) -- this is the
  "clip, then check wall, then fall back to the ORIGINAL state s (not
  the clipped candidate)" behavior from EnvironmentSplittingPath.step,
  see ch3-analysis.md section 6.
* the two goals pay different rewards: E from (4,2) -> (5,2) reward=1,
  terminal; E from (4,0) -> (5,0) reward=0, terminal.
* stepping from the split state (2,1) with N/E/S all succeed (S leads to
  (2,0), which is open, not a wall -- unlike the (0,1)/(0,0) case).
"""
import pytest

from src.chapters.ch3.factory.environment_parameters_splitting_factory import (
    produce,
)
from src.chapters.ch3.implem.environment_splitting_path import (
    EnvironmentSplittingPath,
)
from src.core.gridrl.action_grid import ActionGrid
from src.core.gridrl.state_grid import StateGrid


@pytest.fixture
def environment():
    return EnvironmentSplittingPath.of(produce())


def _assert_step(environment, start, action, expected_next, expected_reward,
                  expected_is_fail, expected_is_terminal):
    sr = environment.step(start, action)
    assert sr.s_next == expected_next
    assert sr.reward == pytest.approx(expected_reward)
    assert sr.is_fail == expected_is_fail
    assert sr.is_terminal == expected_is_terminal


@pytest.mark.parametrize(
    "action, expected_next, reward, is_fail, is_terminal",
    [
        (ActionGrid.N, StateGrid.of(0, 1), 0.0, False, False),
        (ActionGrid.E, StateGrid.of(1, 1), 0.0, False, False),
        (ActionGrid.S, StateGrid.of(0, 1), 0.0, False, False),  # (0,0) is a wall -> stays put
    ],
)
def test_from_0_1(environment, action, expected_next, reward, is_fail, is_terminal):
    _assert_step(environment, StateGrid.of(0, 1), action, expected_next, reward, is_fail, is_terminal)


@pytest.mark.parametrize(
    "action, expected_next, reward, is_fail, is_terminal",
    [
        (ActionGrid.N, StateGrid.of(2, 2), 0.0, False, False),
        (ActionGrid.E, StateGrid.of(2, 1), 0.0, False, False),  # (3,1) is a wall -> stays put
        (ActionGrid.S, StateGrid.of(2, 0), 0.0, False, False),
    ],
)
def test_from_split_2_1(environment, action, expected_next, reward, is_fail, is_terminal):
    _assert_step(environment, StateGrid.of(2, 1), action, expected_next, reward, is_fail, is_terminal)


@pytest.mark.parametrize(
    "action, expected_next, reward, is_fail, is_terminal",
    [
        (ActionGrid.N, StateGrid.of(4, 2), 0.0, False, False),  # (4,3) out of bounds -> clipped, not wall
        (ActionGrid.E, StateGrid.of(5, 2), 1.0, False, True),   # coin goal
        (ActionGrid.S, StateGrid.of(4, 2), 0.0, False, False),  # (4,1) is a wall -> stays put
    ],
)
def test_from_4_2(environment, action, expected_next, reward, is_fail, is_terminal):
    _assert_step(environment, StateGrid.of(4, 2), action, expected_next, reward, is_fail, is_terminal)


@pytest.mark.parametrize(
    "action, expected_next, reward, is_fail, is_terminal",
    [
        (ActionGrid.N, StateGrid.of(4, 0), 0.0, False, False),  # (4,1) is a wall -> stays put
        (ActionGrid.E, StateGrid.of(5, 0), 0.0, False, True),   # non-coin goal
        (ActionGrid.S, StateGrid.of(4, 0), 0.0, False, False),  # (4,-1) out of bounds -> clipped
    ],
)
def test_from_4_0(environment, action, expected_next, reward, is_fail, is_terminal):
    _assert_step(environment, StateGrid.of(4, 0), action, expected_next, reward, is_fail, is_terminal)


def test_step_raises_for_invalid_action(environment):
    with pytest.raises(ValueError):
        environment.step(StateGrid.of(0, 1), ActionGrid.W)


def test_environment_name():
    environment = EnvironmentSplittingPath.of(produce())
    assert environment.name() == "Splitting"
