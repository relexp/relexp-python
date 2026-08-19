"""Tests for chapters.ch14's ``ActionSelectorPong`` -- the rollout
action-SEQUENCE generator.

Java reference: chapters.ch14.implem.pong.ActionSelectorPong
(C:\\JavaCode\\relexp-java\\src\\main\\java\\chapters\\ch14\\implem\\pong\\ActionSelectorPong.java),
translated from
C:\\JavaCode\\relexp-java\\src\\test\\java\\chapters\\ch14\\TestActionSelectorPong.java.

Behavior to preserve (ch14-analysis.md sections 2/6/10):

* ``select_actions(depth)`` returns a sequence of exactly ``depth``
  actions.
* The 2-action "working set" a sequence is drawn from is always
  ``{STILL, LEFT}``, ``{STILL, RIGHT}``, or ``{LEFT, RIGHT}`` -- but
  ``{LEFT, RIGHT}`` (both directions at once) is explicitly EXCLUDED by
  ``get_possible_actions``'s reject-and-reshuffle loop, so a generated
  sequence NEVER contains both ``LEFT`` and ``RIGHT``.
* With ``prob_change=0`` the whole sequence is exactly 1 distinct action
  (no switching ever happens).
* With ``prob_change=0.5`` the sequence has 1 or 2 distinct actions.

Deliberately NOT tested here (per ch14-analysis.md section 10, "the
single biggest judgment call in this chapter's translation"): WHICH of
the 2 shuffled candidate actions is chosen as the sequence's FIRST
action. The Java source's ``RandUtil.getRandomIntNumber(0, N_ACTIONS-1)``
call (``N_ACTIONS=2``) always evaluates to index ``0`` due to how Java
truncates ``(int)(Math.random()*(maxExclusive-min))`` when
``maxExclusive=1`` -- so the "randomly pick the first action" is
DETERMINISTIC in the shipped Java, likely unintentionally. No Java test
(including this ported file) asserts anything that would distinguish
this from genuine randomness, and this test suite deliberately follows
that same discipline: whether the Python port reproduces the exact
always-index-0 quirk or genuinely randomizes the first action is a
decision for chapter-converter/python-reviewer to make explicitly (see
``claude/translation/ch14-test-notes.md`` for this flagged ambiguity),
not something pinned down here.

Assumed module paths: ``src/chapters/ch14/implem/pong/action_selector_pong.py``
(``ActionSelectorPong.of(prob_action_change) -> ActionSelectorPong``,
``.select_actions(depth) -> list[ActionPong]``),
``src/chapters/ch14/implem/pong/action_pong.py``
(``ActionPong.LEFT/STILL/RIGHT``).
"""
import pytest

from src.chapters.ch14.implem.pong.action_pong import ActionPong
from src.chapters.ch14.implem.pong.action_selector_pong import ActionSelectorPong

DEPTH = 5


@pytest.fixture
def selector_mixed():
    return ActionSelectorPong.of(0.5)


@pytest.fixture
def selector_homogeneous():
    return ActionSelectorPong.of(0.0)


def test_select_actions_returns_exactly_depth_actions(selector_mixed):
    actions = selector_mixed.select_actions(DEPTH)
    assert len(actions) == DEPTH


def test_select_actions_mixed_has_one_or_two_distinct_actions_never_both_directions(selector_mixed):
    for _ in range(20):
        actions = selector_mixed.select_actions(DEPTH)
        num_distinct = len(set(actions))
        is_left_and_right = ActionPong.LEFT in actions and ActionPong.RIGHT in actions

        assert num_distinct in (1, 2)
        assert is_left_and_right is False


def test_select_actions_homogeneous_never_switches(selector_homogeneous):
    for _ in range(20):
        actions = selector_homogeneous.select_actions(DEPTH)
        assert len(set(actions)) == 1
