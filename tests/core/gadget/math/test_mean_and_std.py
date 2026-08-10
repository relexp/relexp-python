"""Tests for the new ``core.foundation.gadget.math.MeanAndStd``.

Java reference: core.foundation.gadget.math.MeanAndStd
(C:\\JavaCode\\relexp-java\\src\\main\\java\\core\\foundation\\gadget\\math\\MeanAndStd.java)

Trivial ``record(mean, std)`` with an ``of(mean, std)`` factory that
validates ``std >= 0`` (``Preconditions.checkArgument``). Needed only by
the Road scenario's (possibly stochastic) fail reward
(``EnvironmentParametersRoad.rewardAtFailPos``, ch4-analysis.md section
4). No direct Java test exists; added per this agent's spec ("parameter
handling").
"""
import pytest

from src.core.gadget.math.mean_and_std import MeanAndStd


def test_of_stores_mean_and_std():
    m = MeanAndStd.of(-100.0, 30.0)
    assert m.mean == pytest.approx(-100.0)
    assert m.std == pytest.approx(30.0)


def test_of_allows_zero_std_for_a_deterministic_reward():
    """Road's produceRoadFixedFailReward() uses std=0 -- must be allowed,
    not rejected as 'no variance'."""
    m = MeanAndStd.of(-100.0, 0.0)
    assert m.std == pytest.approx(0.0)


def test_of_rejects_negative_std():
    with pytest.raises(ValueError):
        MeanAndStd.of(-100.0, -1.0)
