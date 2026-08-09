"""Tests for the new shared ``core.gridrl.ActionGrid``.

Java reference: core.gridrl.ActionGrid, core.gridrl.GridActionProperties
(C:\\JavaCode\\relexp-java\\src\\main\\java\\core\\gridrl\\ActionGrid.java,
 .../GridActionProperties.java)

Java is a 4-member enum {N, E, S, W}, each carrying a
``GridActionProperties(deltaX, deltaY, arrow)``. Chapter 3 itself only
ever uses N, E, S (its ``EnvironmentParametersSplittingFactory`` restricts
``validActions`` to those three -- West is commented out as "not
possible") but ``ActionGrid`` is shared core surface for chapters 4-7, so
all four members and ``random()`` are specified here.

Expected Python shape (idiomatic ``Enum`` with per-member data instead of
Java's enum-of-a-nested-record pattern):

* ``ActionGrid.N/E/S/W`` -- members exposing ``.delta_x: int``,
  ``.delta_y: int``, ``.arrow: str``.
* ``str(action)`` -- returns the arrow symbol (Java overrides
  ``toString()`` to return ``properties.arrow()``).
* ``ActionGrid.get_all_actions() -> list[ActionGrid]`` -- all 4, in
  N, E, S, W order (matches ``List.of(N, E, S, W)``).
* ``ActionGrid.max_nof_actions() -> int`` -- 4.
* ``ActionGrid.random() -> ActionGrid`` -- uniformly random member (not
  used by chapter 3 directly, but part of the shared enum per
  ch3-analysis.md section 4).
"""
from src.core.gridrl.action_grid import ActionGrid


def test_deltas_match_compass_directions():
    assert (ActionGrid.N.delta_x, ActionGrid.N.delta_y) == (0, 1)
    assert (ActionGrid.E.delta_x, ActionGrid.E.delta_y) == (1, 0)
    assert (ActionGrid.S.delta_x, ActionGrid.S.delta_y) == (0, -1)
    assert (ActionGrid.W.delta_x, ActionGrid.W.delta_y) == (-1, 0)


def test_str_returns_arrow_symbol():
    assert str(ActionGrid.N) == "\u2191"
    assert str(ActionGrid.E) == "\u2192"
    assert str(ActionGrid.S) == "\u2193"
    assert str(ActionGrid.W) == "\u2190"


def test_get_all_actions_returns_all_four_in_order():
    assert ActionGrid.get_all_actions() == [
        ActionGrid.N,
        ActionGrid.E,
        ActionGrid.S,
        ActionGrid.W,
    ]


def test_max_nof_actions_is_four():
    assert ActionGrid.max_nof_actions() == 4


def test_random_always_returns_a_valid_member():
    for _ in range(50):
        assert ActionGrid.random() in ActionGrid.get_all_actions()
