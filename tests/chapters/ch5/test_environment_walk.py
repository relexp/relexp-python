"""Translated from TestEnvironmentWalk.java
(C:\\JavaCode\\relexp-java\\src\\test\\java\\chapters\\ch5\\TestEnvironmentWalk.java).

Java uses ``@ParameterizedTest @CsvSource`` decoded through
``ParamMcTestDecoder.ofWalk``. Python translates the six CSV rows
directly as ``pytest.mark.parametrize`` tuples -- no decoder class
needed (see tests/chapters/ch3/test_environment_splitting_path.py for
the same established simplification).

The six cases fully pin ``EnvironmentWalk.step``'s semantics for every
reachable (state, action) pair (x in {2,3,4}, both actions): a symmetric
1-D walk with absorbing failure at x=1 (reward -1) and absorbing success
at x=5 (reward +1), zero reward on every non-terminal transition.
"""
import pytest

from src.chapters.ch5.factory.grid_parameters_walk_factory import (
    produce as produce_parameters,
)
from src.chapters.ch5.implem.walk.action_walk import ActionWalk
from src.chapters.ch5.implem.walk.environment_walk import EnvironmentWalk
from src.chapters.ch5.implem.walk.state_walk import StateWalk


@pytest.fixture
def environment():
    return EnvironmentWalk.of(produce_parameters())


@pytest.mark.parametrize(
    "x, action, x_next, reward, is_fail, is_terminal",
    [
        (2, ActionWalk.W, 1, -1.0, True, True),
        (2, ActionWalk.E, 3, 0.0, False, False),
        (3, ActionWalk.W, 2, 0.0, False, False),
        (3, ActionWalk.E, 4, 0.0, False, False),
        (4, ActionWalk.W, 3, 0.0, False, False),
        (4, ActionWalk.E, 5, 1.0, False, True),
    ],
)
def test_step_matches_java_reference_cases(
    environment, x, action, x_next, reward, is_fail, is_terminal
):
    sr = environment.step(StateWalk.of(x), action)
    assert sr.s_next == StateWalk.of(x_next)
    assert sr.reward == pytest.approx(reward)
    assert sr.is_fail == is_fail
    assert sr.is_terminal == is_terminal


def test_environment_name():
    environment = EnvironmentWalk.of(produce_parameters())
    assert environment.name() == "walk"
