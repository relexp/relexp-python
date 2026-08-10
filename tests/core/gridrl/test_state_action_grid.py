"""Tests for the new ``core.gridrl.StateActionGrid``.

Java reference: core.gridrl.StateActionGrid
(C:\\JavaCode\\relexp-java\\src\\main\\java\\core\\gridrl\\StateActionGrid.java)

Java is a plain ``record(state, action)`` with an ``of(state, action)``
factory (records get value-based ``equals``/``hashCode`` for free, which
is exactly what ``StateActionMemoryGrid`` relies on to use it as a
``Map<StateActionGrid, Double>`` key). Per ch4-analysis.md section 4/9:
translated as a frozen (hashable) dataclass -- mirrors ``StateGrid``'s
existing translation pattern (src/core/gridrl/state_grid.py).

No direct Java test exists; added per this agent's spec ("memory
behavior" -- this is the dict key type underlying
``StateActionMemoryGrid``, see test_state_action_memory_grid.py).
"""
import pytest

from src.core.gridrl.action_grid import ActionGrid
from src.core.gridrl.state_action_grid import StateActionGrid
from src.core.gridrl.state_grid import StateGrid


def test_of_builds_from_a_state_and_action():
    sa = StateActionGrid.of(StateGrid.of(1, 2), ActionGrid.N)
    assert sa.state == StateGrid.of(1, 2)
    assert sa.action == ActionGrid.N


def test_equal_state_and_action_pairs_compare_equal():
    a = StateActionGrid.of(StateGrid.of(1, 2), ActionGrid.N)
    b = StateActionGrid.of(StateGrid.of(1, 2), ActionGrid.N)
    assert a == b
    assert hash(a) == hash(b)


def test_different_actions_are_not_equal():
    a = StateActionGrid.of(StateGrid.of(1, 2), ActionGrid.N)
    b = StateActionGrid.of(StateGrid.of(1, 2), ActionGrid.E)
    assert a != b


def test_different_states_are_not_equal():
    a = StateActionGrid.of(StateGrid.of(1, 2), ActionGrid.N)
    b = StateActionGrid.of(StateGrid.of(2, 2), ActionGrid.N)
    assert a != b


def test_usable_as_a_dict_key():
    """This is the exact usage pattern StateActionMemoryGrid relies on
    (Map<StateActionGrid, Double> in Java)."""
    memory: dict[StateActionGrid, float] = {}
    memory[StateActionGrid.of(StateGrid.of(0, 0), ActionGrid.E)] = 1.5
    assert memory[StateActionGrid.of(StateGrid.of(0, 0), ActionGrid.E)] == pytest.approx(1.5)
    assert StateActionGrid.of(StateGrid.of(0, 0), ActionGrid.W) not in memory
