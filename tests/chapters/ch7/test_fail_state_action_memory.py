"""Tests for the new ``chapters.ch7.domain.safety_layer.FailStateActionMemory``.

Java reference: chapters.ch7.domain.safety_layer.FailStateActionMemory
(C:\\JavaCode\\relexp-java\\src\\main\\java\\chapters\\ch7\\domain\\safety_layer\\FailStateActionMemory.java),
translated from TestFailStateActionMemory.java
(C:\\JavaCode\\relexp-java\\src\\test\\java\\chapters\\ch7\\TestFailStateActionMemory.java).

A ``Set[StateActionGrid]`` of previously-failing (state, action) pairs.
``get_non_fail_actions(s)`` starts from ALL of
``dependencies.environment.informer().get_valid_actions()`` (per
ch7-analysis.md section 10 -- mirror ``environment().informer()``, not
``informer_params``, even though the two are the same object today) and
removes every action known to fail from ``s``.

Expected interface (ch7-analysis.md section 9):

* ``FailStateActionMemory.empty(dependencies) -> FailStateActionMemory``
* ``FailStateActionMemory.of(dependencies, fail_memory: set[StateActionGrid]) -> FailStateActionMemory``
* ``.contains(sa: StateActionGrid) -> bool``
* ``.add(sa: StateActionGrid) -> None``
* ``.size() -> int``
* ``.get_non_fail_actions(s: StateGrid) -> list[ActionGrid]``
"""
import pytest

from src.chapters.ch7.domain.safety_layer.fail_state_action_memory import FailStateActionMemory
from src.chapters.ch7.factory.trainer_dependency_safe_factory import treasure_for_test
from src.core.gridrl.action_grid import ActionGrid
from src.core.gridrl.state_action_grid import StateActionGrid
from src.core.gridrl.state_grid import StateGrid


@pytest.fixture
def dependencies():
    return treasure_for_test()


@pytest.fixture
def state_action(dependencies):
    state = StateGrid.of(0, 0)
    action = ActionGrid.E
    return dependencies, state, action, StateActionGrid.of(state, action)


def test_empty_memory(state_action):
    dependencies, state, action, sa = state_action
    memory = FailStateActionMemory.empty(dependencies)
    assert memory.contains(sa) is False
    assert action in memory.get_non_fail_actions(state)
    assert memory.size() == 0


def test_add_and_contains(state_action):
    dependencies, state, action, sa = state_action
    memory = FailStateActionMemory.empty(dependencies)
    memory.add(sa)
    assert memory.contains(sa) is True
    assert action not in memory.get_non_fail_actions(state)
    assert memory.size() == 1


def test_get_non_fail_actions_excludes_only_the_failed_action(state_action):
    dependencies, state, action, sa = state_action
    memory = FailStateActionMemory.empty(dependencies)
    memory.add(sa)
    non_fail_actions = memory.get_non_fail_actions(state)
    assert action not in non_fail_actions
    assert len(non_fail_actions) > 0
    assert memory.size() == 1


def test_of_constructs_from_an_existing_set(state_action):
    dependencies, state, action, sa = state_action
    memory = FailStateActionMemory.of(dependencies, {sa})
    assert memory.contains(sa) is True


def test_add_same_pair_twice_keeps_size_one(state_action):
    dependencies, state, action, sa = state_action
    memory = FailStateActionMemory.empty(dependencies)
    memory.add(sa)
    memory.add(sa)
    assert memory.size() == 1


def test_add_two_distinct_pairs_gives_size_two(state_action):
    dependencies, state, action, sa = state_action
    memory = FailStateActionMemory.empty(dependencies)
    memory.add(sa)
    memory.add(StateActionGrid.of(state, ActionGrid.S))
    assert memory.size() == 2


def test_get_non_fail_actions_for_an_untouched_state_returns_all_valid_actions(dependencies):
    """No entries at all for this state -> every valid action passes through."""
    memory = FailStateActionMemory.empty(dependencies)
    state = StateGrid.of(3, 1)
    non_fail_actions = memory.get_non_fail_actions(state)
    assert set(non_fail_actions) == set(dependencies.environment.informer().get_valid_actions())


def test_get_non_fail_actions_only_removes_entries_for_the_queried_state(dependencies):
    """A fail recorded at a DIFFERENT state must not affect this state's
    non-fail-action set -- ``get_non_fail_actions`` filters by state
    equality, not merely by action."""
    memory = FailStateActionMemory.empty(dependencies)
    memory.add(StateActionGrid.of(StateGrid.of(1, 1), ActionGrid.N))
    other_state = StateGrid.of(2, 1)
    assert ActionGrid.N in memory.get_non_fail_actions(other_state)
