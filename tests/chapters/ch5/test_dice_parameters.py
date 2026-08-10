"""Tests for ``implem.dice.dice_parameters.DiceParameters``.

Java reference: chapters.ch5.implem.dice.DiceParameters
(C:\\JavaCode\\relexp-java\\src\\main\\java\\chapters\\ch5\\implem\\dice\\DiceParameters.java)

No Java test exists; added per this agent's spec ("parameter handling").
Already exercised indirectly through test_environment_dice.py's
deterministic bust/terminal-after-two-throws cases, but pinned directly
here too since ``isTerminalNonFail``/``isFail``'s exact boundary values
(``count>=2``, ``sum>8`` -- NOT ``sum>=8``) are easy to get off-by-one.
Java: ``minScore()=1``, ``maxScore()=6``.
"""
from src.chapters.ch5.implem.dice.dice_parameters import DiceParameters
from src.chapters.ch5.implem.dice.state_dice import StateDice


def test_min_and_max_score():
    parameters = DiceParameters.create()
    assert parameters.min_score() == 1
    assert parameters.max_score() == 6


def test_is_terminal_non_fail_boundary_is_count_at_least_two():
    parameters = DiceParameters.create()
    assert not parameters.is_terminal_non_fail(StateDice.of(0, 1))
    assert parameters.is_terminal_non_fail(StateDice.of(0, 2))
    assert parameters.is_terminal_non_fail(StateDice.of(0, 3))


def test_is_fail_boundary_is_sum_strictly_greater_than_eight():
    """Pins the exact boundary: sum=8 is NOT a fail, sum=9 IS -- an
    off-by-one here (``sum>=8``) would silently classify legitimate
    8-point hands as busts."""
    parameters = DiceParameters.create()
    assert not parameters.is_fail(StateDice.of(8, 1))
    assert parameters.is_fail(StateDice.of(9, 1))
