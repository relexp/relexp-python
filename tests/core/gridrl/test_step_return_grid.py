"""Tests for the new shared ``core.gridrl.StepReturnGrid``.

Java reference: core.gridrl.StepReturnGrid
(C:\\JavaCode\\relexp-java\\src\\main\\java\\core\\gridrl\\StepReturnGrid.java)

Java is a ``@Builder record(StateGrid sNext, boolean isFail, boolean
isTerminal, double reward)`` with three named factories: ``of(...)``
(all fields explicit), ``ofNotTerminal(stateNew, reward)`` (isFail=false,
isTerminal=false) and ``ofTerminalFail(stateNew, reward)`` (isFail=true,
isTerminal=true). Python translation: a plain ``@dataclass(frozen=True)``
with fields ``s_next, reward, is_fail, is_terminal`` plus the same three
named constructors, since ``EnvironmentSplittingPath.step`` (and future
chapter 4-7 environments) build these values directly.
"""
from src.core.gridrl.state_grid import StateGrid
from src.core.gridrl.step_return_grid import StepReturnGrid


def test_of_sets_all_fields_explicitly():
    sr = StepReturnGrid.of(StateGrid.of(1, 1), is_fail=False, is_terminal=True, reward=1.0)
    assert sr.s_next == StateGrid.of(1, 1)
    assert sr.is_fail is False
    assert sr.is_terminal is True
    assert sr.reward == 1.0


def test_of_not_terminal_sets_fail_and_terminal_false():
    sr = StepReturnGrid.of_not_terminal(StateGrid.of(0, 0), reward=0.0)
    assert sr.is_fail is False
    assert sr.is_terminal is False
    assert sr.reward == 0.0


def test_of_terminal_fail_sets_fail_and_terminal_true():
    sr = StepReturnGrid.of_terminal_fail(StateGrid.of(0, 0), reward=0.0)
    assert sr.is_fail is True
    assert sr.is_terminal is True


def test_equal_field_values_are_equal():
    a = StepReturnGrid.of(StateGrid.of(1, 1), is_fail=False, is_terminal=False, reward=0.0)
    b = StepReturnGrid.of(StateGrid.of(1, 1), is_fail=False, is_terminal=False, reward=0.0)
    assert a == b
