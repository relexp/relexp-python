"""Tests for chapters.ch12's ``StatePendulum``.

Java reference: chapters.ch12.domain.inv_pendulum.environment.core.StatePendulum
(C:\\JavaCode\\relexp-java\\src\\main\\java\\chapters\\ch12\\domain\\inv_pendulum\\environment\\core\\StatePendulum.java),
translated from
C:\\JavaCode\\relexp-java\\src\\test\\java\\chapters\\ch12\\TestStatePendulum.java.

NOTE (ch12-analysis.md section 7): Java's ``toString()`` is
``"State{nOccupied=1.1, angularSpeed=2.111}"`` -- "nOccupied" is a
copy-paste leftover from grid-world code, not "angle". Per this agent's
brief, the Python repr/str uses a sensible ``angle=`` label instead; this
is cosmetic Java debt not worth replicating verbatim.

Assumed module path: ``src/chapters/ch12/domain/inv_pendulum/environment/state_pendulum.py``
(``StatePendulum`` dataclass with fields ``angle``, ``angular_speed``,
``n_steps``; ``StatePendulum.of_start(angle, angular_speed)`` (n_steps=0),
``StatePendulum.of(angle, angular_speed, n_steps)``, ``.as_list() ->
[angle, angular_speed]``, ``StatePendulum.get_state_pendulum_list(list_of_lists)``
batch constructor used by ``MockedTrainDataFactory``-style test data).
"""
import pytest

from src.chapters.ch12.domain.inv_pendulum.environment.state_pendulum import StatePendulum

TOL = 0.01


def test_of_start_sets_zero_n_steps():
    state = StatePendulum.of_start(1.0, 2.0)
    assert state.angle == pytest.approx(1.0, abs=TOL)
    assert state.angular_speed == pytest.approx(2.0, abs=TOL)
    assert state.n_steps == 0


def test_of_sets_all_fields():
    state = StatePendulum.of(1.0, 2.0, 3)
    assert state.angle == pytest.approx(1.0, abs=TOL)
    assert state.angular_speed == pytest.approx(2.0, abs=TOL)
    assert state.n_steps == 3


def test_as_list_is_angle_then_angular_speed():
    state = StatePendulum.of(1.0, 2.0, 3)
    assert state.as_list() == pytest.approx([1.0, 2.0])


def test_str_uses_a_sensible_angle_label_not_javas_nOccupied_typo():
    """Deliberate deviation from the Java toString() (see module
    docstring): the Python repr/str must be recognizably about `angle`,
    not carry over Java's copy-pasted grid-world "nOccupied" label."""
    state = StatePendulum.of(1.1, 2.1111, 3)
    text = str(state)
    assert "angle" in text.lower()
    assert "nOccupied" not in text


def test_get_state_pendulum_list_builds_one_state_per_row():
    rows = [[0.1, 0.2], [-0.5, 1.5], [0.0, 0.0]]
    states = StatePendulum.get_state_pendulum_list(rows)
    assert len(states) == 3
    for state, row in zip(states, rows):
        assert state.angle == pytest.approx(row[0])
        assert state.angular_speed == pytest.approx(row[1])
        assert state.n_steps == 0
