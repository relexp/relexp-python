"""New tests for ``implem.dice.environment_dice.EnvironmentDice`` (no
Java test exists -- ch5-analysis.md section 7 confirms dice has zero
Java test coverage, so these are designed from first principles by
reading ``EnvironmentDice.java`` directly
(C:\\JavaCode\\relexp-java\\src\\main\\java\\chapters\\ch5\\implem\\dice\\EnvironmentDice.java)).

Per this agent's spec: "throw increasing sum/count, stop ending the
episode, busting resetting sum to 0 with reward 0, terminal-after-2-
throws coverage" -- exactly what ch5-analysis.md section 7 recommends.

The drawn score itself is randomized (unseeded -- Java: ``RandUtil
.getRandomIntNumber(minScore, maxScore+1)``, i.e. uniform over 1..6
inclusive), so most cases here use starting sums chosen so the OUTCOME
is deterministic regardless of the random draw (e.g. starting at sum=8
guarantees a bust no matter which 1-6 is drawn), rather than mocking the
RNG -- avoiding coupling the test to an unspecified internal RNG call
signature while still pinning exact, deterministic behavior.

THE key documented quirk (ch5-analysis.md section 6): on a FAIL
transition, the resulting state's sum is reset to 0 (not left at the
over-8 value), and since ``reward = isTerminal ? newState.sum() : 0``,
a failed game's reward is exactly 0.0 -- NOT a negative penalty. Do not
"fix" this to a negative fail reward; Java's actual behavior is
reward-of-zero-on-fail (test_busting below pins this exactly).
"""
import pytest

from src.chapters.ch5.implem.dice.action_dice import ActionDice
from src.chapters.ch5.implem.dice.environment_dice import EnvironmentDice
from src.chapters.ch5.implem.dice.state_dice import StateDice


@pytest.fixture
def environment():
    return EnvironmentDice.create()


def test_environment_name(environment):
    assert environment.name() == "Dice"


def test_throwing_from_the_start_state_increases_sum_and_count_without_terminating(environment):
    for _ in range(100):
        sr = environment.step(StateDice.of(0, 0), ActionDice.T)
        assert 1 <= sr.s_next.sum <= 6
        assert sr.s_next.count == 1
        assert sr.is_fail is False
        assert sr.is_terminal is False
        assert sr.reward == pytest.approx(0.0)


def test_stopping_ends_the_episode_immediately_without_changing_sum(environment):
    sr = environment.step(StateDice.of(3, 0), ActionDice.S)
    assert sr.s_next.sum == 3
    assert sr.s_next.count == 0  # S has deltaCount=0
    assert sr.is_terminal is True
    assert sr.is_fail is False
    assert sr.reward == pytest.approx(3.0)


def test_stopping_at_zero_terminates_with_zero_reward(environment):
    sr = environment.step(StateDice.of(0, 0), ActionDice.S)
    assert sr.is_terminal is True
    assert sr.reward == pytest.approx(0.0)


def test_second_throw_always_terminates_after_two_throws_without_necessarily_busting(environment):
    """From sum=2, count=1: any draw (1-6) keeps the new sum at or below
    8 (max 2+6=8), so this deterministically never busts, but DOES always
    terminate because count reaches 2 (isTerminalNonFail: count>=2)."""
    for _ in range(100):
        sr = environment.step(StateDice.of(2, 1), ActionDice.T)
        assert sr.s_next.count == 2
        assert sr.is_fail is False
        assert sr.is_terminal is True
        assert 3 <= sr.s_next.sum <= 8
        assert sr.reward == pytest.approx(sr.s_next.sum)


def test_busting_resets_sum_to_zero_and_reward_is_zero_not_negative(environment):
    """From sum=8, count=1: ANY draw (1-6) pushes the new sum to 9-14,
    always > 8, so this deterministically always busts. The documented
    Java quirk: on bust, sNext resets to (sum=0, count=newCount), and
    reward = isTerminal ? newState.sum() : 0 reads the ALREADY-RESET sum
    -- so reward is 0.0, not a negative penalty."""
    for _ in range(100):
        sr = environment.step(StateDice.of(8, 1), ActionDice.T)
        assert sr.is_fail is True
        assert sr.s_next.sum == 0
        assert sr.s_next.count == 2
        assert sr.is_terminal is True
        assert sr.reward == pytest.approx(0.0)
