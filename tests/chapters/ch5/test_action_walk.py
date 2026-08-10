"""Tests for ``implem.walk.action_walk.ActionWalk``.

Java reference: chapters.ch5.implem.walk.ActionWalk
(C:\\JavaCode\\relexp-java\\src\\main\\java\\chapters\\ch5\\implem\\walk\\ActionWalk.java)

No Java test exists for this enum directly (its ``deltaX``/arrow
behavior is exercised only implicitly through TestEnvironmentWalk); added
per this agent's spec ("action selection"). Java: ``W(deltaX=-1,"<-")``,
``E(deltaX=+1,"->")``; ``toString()`` returns the arrow glyph, not the
enum member name; ``.random()`` picks uniformly between the two members
via ``RandUtil`` (translates to Python's unseeded ``random`` module, per
this codebase's established pattern -- see ``ActionGrid.random()``).
"""
from src.chapters.ch5.implem.walk.action_walk import ActionWalk


def test_west_has_delta_x_negative_one():
    assert ActionWalk.W.delta_x == -1


def test_east_has_delta_x_positive_one():
    assert ActionWalk.E.delta_x == 1


def test_str_returns_the_arrow_glyph_not_the_member_name():
    assert str(ActionWalk.W) == "\u2190"
    assert str(ActionWalk.E) == "\u2192"


def test_random_only_ever_returns_w_or_e():
    for _ in range(100):
        assert ActionWalk.random() in (ActionWalk.W, ActionWalk.E)


def test_random_eventually_returns_both_actions():
    draws = {ActionWalk.random() for _ in range(200)}
    assert draws == {ActionWalk.W, ActionWalk.E}
