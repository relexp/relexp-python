"""Tests for the new ``chapters.ch8.domain.environment.ActionParking``.

Java reference: chapters.ch8.domain.environment.core.ActionParking
(C:\\JavaCode\\relexp-java\\src\\main\\java\\chapters\\ch8\\domain\\environment\\core\\ActionParking.java).

No dedicated Java test file exists for this enum, but its ordinals are
load-bearing for ``AgentMemoryFactory.getMockedValue`` (Java:
``a.ordinal()``, confirmed by ch8-analysis.md section 2: ``REJECT``
declared first -> ordinal 0, ``ACCEPT`` second -> ordinal 1) and for the
argmax tie-break in ``AgentParking.chooseActionNoExploration`` (section
10: unspecified in Java, but a Python ``max(...)`` over
``[ACCEPT, REJECT]`` deterministically prefers ``ACCEPT`` on an exact tie
-- pinned directly in test_agent_parking.py). Added directly per this
agent's spec ("parameter handling", "action selection").
"""
import pytest

from src.chapters.ch8.domain.environment.action_parking import ActionParking


def test_reject_ordinal_is_zero():
    assert ActionParking.REJECT.ordinal == 0


def test_accept_ordinal_is_one():
    assert ActionParking.ACCEPT.ordinal == 1


def test_letters_match_java():
    assert ActionParking.ACCEPT.letter == "A"
    assert ActionParking.REJECT.letter == "R"


def test_all_actions_is_accept_then_reject():
    assert ActionParking.all_actions() == [ActionParking.ACCEPT, ActionParking.REJECT]


def test_max_nof_actions_is_two():
    assert ActionParking.max_nof_actions() == 2


def test_random_returns_a_member_of_all_actions():
    for _ in range(20):
        assert ActionParking.random() in ActionParking.all_actions()
