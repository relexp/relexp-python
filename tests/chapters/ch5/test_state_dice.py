"""Tests for ``implem.dice.state_dice.StateDice``.

Java reference: chapters.ch5.implem.dice.StateDice
(C:\\JavaCode\\relexp-java\\src\\main\\java\\chapters\\ch5\\implem\\dice\\StateDice.java)

No Java test exists; added per this agent's spec ("state transitions" /
"parameter handling"). Java:

    of(sum, count), start() = of(0, 0)
    isValid(): (count==0 && sum==0) || (count==1 && 1<=sum<=6)

``isValid`` is used only by the runner's plotting step to skip printing
impossible (sum, count) cells (e.g. count=1 with sum=0 never occurs
given the throw semantics -- a single throw always adds at least 1).
"""
import pytest

from src.chapters.ch5.implem.dice.state_dice import StateDice


def test_start_is_sum_zero_count_zero():
    s = StateDice.start()
    assert s.sum == 0
    assert s.count == 0


def test_of_sets_sum_and_count():
    s = StateDice.of(5, 1)
    assert s.sum == 5
    assert s.count == 1


def test_equal_sum_and_count_are_equal_states():
    assert StateDice.of(3, 1) == StateDice.of(3, 1)


def test_different_sum_or_count_are_distinct_states():
    assert StateDice.of(3, 1) != StateDice.of(4, 1)
    assert StateDice.of(3, 1) != StateDice.of(3, 0)


@pytest.mark.parametrize(
    "sum_, count, expected_valid",
    [
        (0, 0, True),    # start state
        (1, 1, True),    # smallest valid single-throw sum
        (6, 1, True),    # largest valid single-throw sum
        (0, 1, False),   # a single throw can never leave sum at 0
        (7, 1, False),   # a single throw can never exceed 6
        (3, 0, False),   # count=0 requires sum=0
        (0, 2, False),   # isValid's formula only recognizes count in {0,1}
    ],
)
def test_is_valid(sum_, count, expected_valid):
    assert StateDice.of(sum_, count).is_valid() is expected_valid
