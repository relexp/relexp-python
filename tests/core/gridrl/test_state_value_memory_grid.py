"""Tests for the new shared ``core.gridrl.StateValueMemoryGrid``.

Java reference: core.gridrl.StateValueMemoryGrid
(C:\\JavaCode\\relexp-java\\src\\main\\java\\core\\gridrl\\StateValueMemoryGrid.java)

Direct translation of ``TestStateValueMemoryGrid.java``
(C:\\JavaCode\\relexp-java\\src\\test\\java\\chapters\\ch3\\TestStateValueMemoryGrid.java),
which ch3-analysis.md section 7 identifies as CORE-level material
misplaced in the ch3 Java test package -- translated here as a core test,
not duplicated under tests/chapters/ch3.

Java is a dict-backed (``Map<StateGrid, Double>``) tabular memory:

    read(s)      -> mapValue.getOrDefault(s, defaultStateValue)
    write(s, v)  -> mapValue.put(s, v)
    fit(s, valueTar, learningRate):
        valOld = read(s)
        err = valueTar - valOld
        write(s, valOld + learningRate * err)
        return err

Expected Python shape: ``StateValueMemoryGrid`` with ``create_zero_default()``
and ``of(default_state_value)`` factories, ``size()``, ``is_empty()``,
``read(state)``, ``write(state, value)``, ``fit(state, value_tar,
learning_rate) -> float`` (returns the TD-style error).

RL-correctness note (this is the exact update rule
``PolicyEvaluatorSplittingPath.evaluate`` depends on -- see
tests/chapters/ch3/test_policy_evaluator_splitting_path.py): ``fit``
must compute the error against the OLD value (before writing), and the
learning rate must scale only the error term, not the target itself --
i.e. ``new = old + lr * (target - old)``, not e.g. ``new = lr * target +
(1 - lr) * old`` written in a way that silently swaps operand order, and
not ``new = old + lr * target``.
"""
import pytest

from src.core.gridrl.state_grid import StateGrid
from src.core.gridrl.state_value_memory_grid import StateValueMemoryGrid

DEFAULT_STATE_VALUE = 0.0


@pytest.fixture
def state01():
    return StateGrid.of(0, 1)


@pytest.fixture
def memory():
    return StateValueMemoryGrid.of(DEFAULT_STATE_VALUE)


def test_constructor_is_empty(memory):
    assert memory.is_empty()


def test_read_unwritten_state_returns_default(memory, state01):
    assert memory.read(state01) == pytest.approx(DEFAULT_STATE_VALUE)


def test_write_then_read_returns_written_value(memory, state01):
    memory.write(state01, 1.0)
    assert memory.read(state01) == pytest.approx(1.0)


def test_fit_increases_value_toward_higher_target_with_positive_error(memory, state01):
    value0 = memory.read(state01)
    err = memory.fit(state01, 1.0, 0.1)
    value = memory.read(state01)
    assert value > value0
    assert err > 0.0


def test_fit_error_is_target_minus_old_value_not_new_value(memory, state01):
    """Pins the update ORDER: the returned error must be computed against
    the pre-update value, matching Java's `err = valueTar - valOld`
    (before `write` is called), not the post-update value."""
    memory.write(state01, 0.2)
    err = memory.fit(state01, 1.0, 0.5)
    assert err == pytest.approx(0.8)  # 1.0 - 0.2, NOT 1.0 - (post-update value)


def test_fit_applies_learning_rate_only_to_the_error_term():
    memory = StateValueMemoryGrid.of(0.0)
    state = StateGrid.of(0, 0)
    memory.write(state, 0.2)
    memory.fit(state, 1.0, 0.5)
    # new = old + lr * (target - old) = 0.2 + 0.5 * 0.8 = 0.6
    assert memory.read(state) == pytest.approx(0.6)


def test_fit_toward_lower_target_decreases_value_with_negative_error():
    memory = StateValueMemoryGrid.of(0.0)
    state = StateGrid.of(0, 0)
    memory.write(state, 1.0)
    err = memory.fit(state, 0.0, 0.5)
    assert err < 0.0
    assert memory.read(state) == pytest.approx(0.5)


def test_fit_only_touches_the_target_state():
    memory = StateValueMemoryGrid.of(0.0)
    memory.fit(StateGrid.of(0, 0), 1.0, 1.0)
    assert memory.read(StateGrid.of(1, 0)) == pytest.approx(0.0)


def test_size_and_is_empty_reflect_distinct_written_states():
    memory = StateValueMemoryGrid.of(0.0)
    assert memory.size() == 0
    memory.write(StateGrid.of(0, 0), 1.0)
    assert memory.size() == 1
    assert not memory.is_empty()
    memory.write(StateGrid.of(0, 0), 2.0)  # overwrite, not a new state
    assert memory.size() == 1
    memory.write(StateGrid.of(1, 0), 3.0)
    assert memory.size() == 2


def test_create_zero_default_uses_zero_as_default_value():
    memory = StateValueMemoryGrid.create_zero_default()
    assert memory.read(StateGrid.of(0, 0)) == pytest.approx(0.0)
