"""Tests for the new shared ``core.gridrl.StateGrid``.

Java reference: core.gridrl.StateGrid
(C:\\JavaCode\\relexp-java\\src\\main\\java\\core\\gridrl\\StateGrid.java)

Nothing in ``core.gridrl`` exists in Python yet (ch3-analysis.md section
4) -- this is a NEW core package required by chapter 3 and reused by
chapters 4-7. This test file pins down the expected Python shape:

* ``StateGrid`` is an immutable (x, y) integer coordinate value object.
  Java uses a private ``VariablesGrid`` wrapper + hand-written
  ``equals``/``hashCode`` (by (x, y)) purely for Lombok-boilerplate
  reasons -- the idiomatic Python translation is a plain
  ``@dataclass(frozen=True)`` with fields ``x: int, y: int``, which gets
  correct value-equality and hashability for free (usable as dict/set
  keys, exactly like Java's states are used as ``Set<StateGrid>`` /
  ``Map<StateGrid, Double>`` keys throughout core.gridrl and chapter 3).
* ``StateGrid.of(x, y)`` -- matches the project's established ``.of()``
  factory convention (see chapters.ch2's TabularMemory.of,
  MemoryFitterOutput.of, etc.) even though a frozen dataclass could also
  be constructed directly as ``StateGrid(x, y)``; both are expected to
  work and to be equal.
* ``apply_action(action)`` -- translates ``StateGrid.ofApplyingAction``:
  returns a NEW StateGrid offset by the action's (delta_x, delta_y),
  unclipped.
* ``clip(xy_min, xy_max)`` -- translates ``StateGrid.clip(PosXyInt,
  PosXyInt)``. Per ch3-analysis.md section 4, Java's trivial ``PosXyInt``
  record is not worth a dedicated Python class; plain ``(x, y)`` int
  tuples are used for the min/max bounds instead. Must reuse
  ``src.core.util.math_util.clip`` internally (already translated for
  chapter 2) rather than reimplementing clamping -- this test only
  checks observable behavior, not the internal call, but see
  ch3-analysis.md section 4 for the explicit reuse instruction.
"""
import pytest

from src.core.gridrl.action_grid import ActionGrid
from src.core.gridrl.state_grid import StateGrid


def test_of_and_direct_construction_are_equal():
    assert StateGrid.of(2, 1) == StateGrid(2, 1)


def test_equal_coordinates_are_equal_and_hash_equal():
    a = StateGrid.of(3, 4)
    b = StateGrid.of(3, 4)
    assert a == b
    assert hash(a) == hash(b)


def test_different_coordinates_are_not_equal():
    assert StateGrid.of(3, 4) != StateGrid.of(4, 3)


def test_usable_as_dict_key():
    memory = {StateGrid.of(0, 1): "value"}
    assert memory[StateGrid.of(0, 1)] == "value"


def test_x_and_y_accessors():
    s = StateGrid.of(5, 2)
    assert s.x == 5
    assert s.y == 2


@pytest.mark.parametrize(
    "action, expected",
    [
        (ActionGrid.N, (2, 2)),
        (ActionGrid.E, (3, 1)),
        (ActionGrid.S, (2, 0)),
        (ActionGrid.W, (1, 1)),
    ],
)
def test_apply_action_offsets_by_action_delta(action, expected):
    s = StateGrid.of(2, 1)
    assert s.apply_action(action) == StateGrid.of(*expected)


def test_apply_action_does_not_mutate_original_state():
    s = StateGrid.of(2, 1)
    s.apply_action(ActionGrid.N)
    assert s == StateGrid.of(2, 1)


def test_clip_within_bounds_is_unchanged():
    s = StateGrid.of(3, 1)
    assert s.clip((0, 0), (5, 2)) == StateGrid.of(3, 1)


def test_clip_clamps_each_axis_independently_to_the_nearer_bound():
    assert StateGrid.of(-1, 5).clip((0, 0), (5, 2)) == StateGrid.of(0, 2)
    assert StateGrid.of(9, -3).clip((0, 0), (5, 2)) == StateGrid.of(5, 0)
