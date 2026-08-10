"""Tests for ``implem.dice.action_dice.ActionDice``.

Java reference: chapters.ch5.implem.dice.ActionDice
(C:\\JavaCode\\relexp-java\\src\\main\\java\\chapters\\ch5\\implem\\dice\\ActionDice.java)

No Java test exists (ch5-analysis.md section 7: dice has no Java test
coverage at all); added per this agent's spec ("action selection"). Java:

    T (throw): increaseInSum(sum) = sum (i.e. add the drawn score),
               deltaCount() = 1, isStopThrowing() = false
    S (stop):  increaseInSum(sum) = 0  (add nothing),
               deltaCount() = 0, isStopThrowing() = true
    random(): uniform over {T, S}
"""
from src.chapters.ch5.implem.dice.action_dice import ActionDice


def test_throw_increases_in_sum_by_the_given_score():
    assert ActionDice.T.increase_in_sum(4) == 4


def test_stop_increases_in_sum_by_zero_regardless_of_score():
    assert ActionDice.S.increase_in_sum(4) == 0


def test_throw_has_delta_count_one():
    assert ActionDice.T.delta_count() == 1


def test_stop_has_delta_count_zero():
    assert ActionDice.S.delta_count() == 0


def test_only_stop_is_stop_throwing():
    assert ActionDice.T.is_stop_throwing() is False
    assert ActionDice.S.is_stop_throwing() is True


def test_random_only_ever_returns_t_or_s():
    for _ in range(100):
        assert ActionDice.random() in (ActionDice.T, ActionDice.S)


def test_random_eventually_returns_both_actions():
    draws = {ActionDice.random() for _ in range(200)}
    assert draws == {ActionDice.T, ActionDice.S}
