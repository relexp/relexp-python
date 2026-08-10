"""Tests for ``factory.grid_parameters_walk_factory.produce()``.

Java reference: chapters.ch5.factory.GridParametersWalkFactory
(C:\\JavaCode\\relexp-java\\src\\main\\java\\chapters\\ch5\\factory\\GridParametersWalkFactory.java)

No Java test exists; added per this agent's spec ("parameter handling").

DELIBERATE DEVIATION FROM THE LITERAL JAVA SOURCE, flagged per
CLAUDE.md's "preserve behavior, not literal bugs" principle
(ch5-analysis.md section 2/10): Java's builder call is
``.xMax(1).xMax(5)`` -- almost certainly a copy-paste typo for
``.xMin(1).xMax(5)`` -- which sets ``xMax`` twice (second call wins,
``xMax=5``) and leaves ``xMin`` at Java's ``int`` default of 0. This is
VERIFIED HARMLESS given the actual reachable state set (only x in
{2,3,4} are ever passed to ``step()``, per ``StartStateSupplierWalk``
and the absorbing fail/terminal states at 1/5): ``clip(x-1, 0, 5)`` and
``clip(x-1, 1, 5)`` produce identical results for every x in {2,3,4}.
Since both values are observably identical in practice, and the chapter's
own constants (``R_FAIL`` at x=1, ``R_TERMINAL_NON_FAIL`` at x=5) clearly
intend a 1-D walk spanning x=1..5, this test pins the CORRECTED,
semantically-intended value ``x_min=1`` rather than the accidental
``x_min=0`` -- per ch5-analysis.md's explicit recommendation. The Java
typo itself is reported here, not silently reproduced.
"""
import pytest

from src.chapters.ch5.factory.grid_parameters_walk_factory import produce
from src.chapters.ch5.implem.walk.state_walk import StateWalk


def test_x_min_and_x_max_are_the_semantically_intended_1_and_5():
    parameters = produce()
    assert parameters.x_min == 1
    assert parameters.x_max == 5


def test_terminal_non_fail_state_is_x_5():
    parameters = produce()
    assert parameters.is_terminal_non_fail(StateWalk.of(5))
    assert not parameters.is_terminal_non_fail(StateWalk.of(1))


def test_fail_state_is_x_1():
    parameters = produce()
    assert parameters.is_fail(StateWalk.of(1))
    assert not parameters.is_fail(StateWalk.of(5))


def test_reward_at_terminal_pos():
    parameters = produce()
    assert parameters.reward_at_terminal_pos(StateWalk.of(1)) == pytest.approx(-1.0)
    assert parameters.reward_at_terminal_pos(StateWalk.of(5)) == pytest.approx(1.0)
