"""Tests for ``domain.trainer_dep.multi_step_result.MultiStepResultGrid``.

Java reference: chapters.ch6.domain.trainer_dep.result_generator.MultiStepResultGrid
(C:\\JavaCode\\relexp-java\\src\\main\\java\\chapters\\ch6\\domain\\trainer_dep\\result_generator\\MultiStepResultGrid.java)
Java test: TestMultiStepResults.java

No RL logic in this class -- a plain value holder (Java ``@Builder
record``) plus one derived boolean. Per ch6-analysis.md section 9, the
Python translation is a frozen dataclass with ``state_future``/
``action_future`` defaulting to ``None`` (the Python idiom for Java's
``Optional.empty()``, following ``ExperienceGrid.action_next``'s existing
precedent in this codebase) rather than wrapping in ``typing.Optional``
at the value level.
"""
import pytest

from src.chapters.ch6.domain.trainer_dep.multi_step_result import MultiStepResultGrid
from src.core.gridrl.action_grid import ActionGrid
from src.core.gridrl.state_grid import StateGrid


def test_fields_round_trip_with_a_present_state_future():
    state = StateGrid.of(0, 0)
    action = ActionGrid.E
    result = MultiStepResultGrid(
        state=state, action=action, sum_rewards=2.0,
        state_future=StateGrid.of(1, 0),
    )
    assert result.state == state
    assert result.action == action
    assert result.sum_rewards == pytest.approx(2.0)
    assert result.state_future == StateGrid.of(1, 0)
    assert result.is_state_future_present() is True


def test_fields_round_trip_with_an_empty_state_future():
    state = StateGrid.of(0, 0)
    action = ActionGrid.E
    result = MultiStepResultGrid(state=state, action=action, sum_rewards=2.0, state_future=None)
    assert result.state == state
    assert result.action == action
    assert result.sum_rewards == pytest.approx(2.0)
    assert result.state_future is None
    assert result.is_state_future_present() is False


def test_state_future_defaults_to_absent_when_omitted():
    result = MultiStepResultGrid(state=StateGrid.of(0, 0), action=ActionGrid.E, sum_rewards=1.0)
    assert result.is_state_future_present() is False
    assert result.action_future is None
