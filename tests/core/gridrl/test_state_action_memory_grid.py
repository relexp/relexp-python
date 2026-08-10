"""Tests for the new ``core.gridrl.StateActionMemoryGrid``.

Java reference: core.gridrl.StateActionMemoryGrid
(C:\\JavaCode\\relexp-java\\src\\main\\java\\core\\gridrl\\StateActionMemoryGrid.java)

Dict-backed ``{StateActionGrid: float}`` memory:

    read(sa)   -> mapValue.getOrDefault(sa, agentParameters.defaultValueStateAction())
    fit(sa, valueTar, learningRate):
        tdMax = agentParameters.tdMax(); require tdMax > 0
        valOld = read(sa)
        err = clip(valueTar - valOld, -tdMax, tdMax)   # <-- clipped BEFORE the lr update
        write(sa, valOld + learningRate * err)
        return err

No direct Java test exists for this class; added per this agent's spec
("Q-value updates... learning-rate behavior... numerical calculations").
Per ch4-analysis.md section 6, this is where TD-error clipping actually
happens (not in the agent or trainer) -- ``td_max`` is per-``AgentGridParameters``,
and most scenarios use "no clipping" (``float('inf')``) except Cliff's
``sutton()`` variant (``td_max=10``). This test suite pins:

* default-value fallback for unread state-actions
* ``fit``'s pre-update error / learning-rate-scales-only-the-error-term
  ordering (mirrors tests/core/gridrl/test_state_value_memory_grid.py's
  coverage of the sibling ``StateValueMemoryGrid``)
* TD-error clipping applied to the error BEFORE the learning-rate update,
  not to the resulting value after
* ``fit`` raising when ``td_max <= 0`` (Java: ``Preconditions.checkArgument(tdMax>0, ...)``)
* ``get_value_of_best_action`` == max over the valid actions' values
* ``read_action_values_in_state`` covers exactly the informer's valid actions
"""
import math

import pytest

from src.core.gridrl.action_grid import ActionGrid
from src.core.gridrl.agent_grid_parameters import AgentGridParameters
from src.core.gridrl.state_action_grid import StateActionGrid
from src.core.gridrl.state_action_memory_grid import StateActionMemoryGrid
from src.core.gridrl.state_grid import StateGrid


class _FakeInformer:
    """Minimal informer test double: only N/E/S are valid actions."""

    def get_valid_actions(self):
        return [ActionGrid.N, ActionGrid.E, ActionGrid.S]


def _params(default_value=0.0, td_max=math.inf):
    return AgentGridParameters(
        environment_name="Fake", default_value_state_action=default_value,
        discount_factor=1.0, td_max=td_max,
    )


@pytest.fixture
def informer():
    return _FakeInformer()


def test_read_unwritten_state_action_returns_the_default(informer):
    memory = StateActionMemoryGrid.of(_params(default_value=5.0), informer)
    assert memory.read(StateGrid.of(0, 0), ActionGrid.N) == pytest.approx(5.0)


def test_write_then_read_returns_the_written_value(informer):
    memory = StateActionMemoryGrid.of(_params(), informer)
    memory.write(StateActionGrid.of(StateGrid.of(0, 0), ActionGrid.N), 3.0)
    assert memory.read(StateGrid.of(0, 0), ActionGrid.N) == pytest.approx(3.0)


def test_get_number_of_fitted_state_actions_counts_distinct_written_pairs(informer):
    memory = StateActionMemoryGrid.of(_params(), informer)
    assert memory.get_number_of_fitted_state_actions() == 0
    memory.write(StateActionGrid.of(StateGrid.of(0, 0), ActionGrid.N), 1.0)
    memory.write(StateActionGrid.of(StateGrid.of(0, 0), ActionGrid.E), 2.0)
    assert memory.get_number_of_fitted_state_actions() == 2
    memory.write(StateActionGrid.of(StateGrid.of(0, 0), ActionGrid.N), 9.0)  # overwrite
    assert memory.get_number_of_fitted_state_actions() == 2


def test_read_action_values_in_state_covers_exactly_the_valid_actions(informer):
    memory = StateActionMemoryGrid.of(_params(default_value=0.0), informer)
    memory.write(StateActionGrid.of(StateGrid.of(0, 0), ActionGrid.N), 7.0)
    values = memory.read_action_values_in_state(StateGrid.of(0, 0))
    assert set(values.keys()) == {ActionGrid.N, ActionGrid.E, ActionGrid.S}
    assert values[ActionGrid.N] == pytest.approx(7.0)
    assert values[ActionGrid.E] == pytest.approx(0.0)  # unwritten -> default


def test_get_value_of_best_action_is_the_max_over_valid_actions(informer):
    memory = StateActionMemoryGrid.of(_params(default_value=0.0), informer)
    memory.write(StateActionGrid.of(StateGrid.of(0, 0), ActionGrid.N), -5.0)
    memory.write(StateActionGrid.of(StateGrid.of(0, 0), ActionGrid.E), 9.0)
    memory.write(StateActionGrid.of(StateGrid.of(0, 0), ActionGrid.S), 3.0)
    assert memory.get_value_of_best_action(StateGrid.of(0, 0)) == pytest.approx(9.0)


def test_fit_error_is_target_minus_old_value_not_post_update_value(informer):
    memory = StateActionMemoryGrid.of(_params(td_max=math.inf), informer)
    memory.write(StateActionGrid.of(StateGrid.of(0, 0), ActionGrid.N), 0.2)
    err = memory.fit(StateGrid.of(0, 0), ActionGrid.N, value_tar=1.0, learning_rate=0.5)
    assert err == pytest.approx(0.8)  # 1.0 - 0.2, not the post-update residual


def test_fit_applies_learning_rate_only_to_the_error_term(informer):
    memory = StateActionMemoryGrid.of(_params(td_max=math.inf), informer)
    memory.write(StateActionGrid.of(StateGrid.of(0, 0), ActionGrid.N), 0.2)
    memory.fit(StateGrid.of(0, 0), ActionGrid.N, value_tar=1.0, learning_rate=0.5)
    # new = old + lr * (target - old) = 0.2 + 0.5*0.8 = 0.6
    assert memory.read(StateGrid.of(0, 0), ActionGrid.N) == pytest.approx(0.6)


def test_fit_only_touches_the_target_state_action_pair(informer):
    memory = StateActionMemoryGrid.of(_params(td_max=math.inf), informer)
    memory.fit(StateGrid.of(0, 0), ActionGrid.N, value_tar=1.0, learning_rate=1.0)
    assert memory.read(StateGrid.of(0, 0), ActionGrid.E) == pytest.approx(0.0)
    assert memory.read(StateGrid.of(1, 0), ActionGrid.N) == pytest.approx(0.0)


def test_fit_clips_the_error_before_scaling_by_the_learning_rate(informer):
    """td_max=10: a raw error of 50 must be clipped to 10 BEFORE the
    learning-rate multiplication, not clipped on the final written value."""
    memory = StateActionMemoryGrid.of(_params(default_value=0.0, td_max=10.0), informer)
    err = memory.fit(StateGrid.of(0, 0), ActionGrid.N, value_tar=50.0, learning_rate=1.0)
    assert err == pytest.approx(10.0)  # clipped, not 50.0
    assert memory.read(StateGrid.of(0, 0), ActionGrid.N) == pytest.approx(10.0)  # old(0) + 1.0*10


def test_fit_clips_negative_errors_symmetrically(informer):
    memory = StateActionMemoryGrid.of(_params(default_value=0.0, td_max=10.0), informer)
    err = memory.fit(StateGrid.of(0, 0), ActionGrid.N, value_tar=-50.0, learning_rate=1.0)
    assert err == pytest.approx(-10.0)


def test_fit_does_not_clip_when_error_is_within_td_max(informer):
    memory = StateActionMemoryGrid.of(_params(default_value=0.0, td_max=10.0), informer)
    err = memory.fit(StateGrid.of(0, 0), ActionGrid.N, value_tar=5.0, learning_rate=1.0)
    assert err == pytest.approx(5.0)


def test_fit_raises_when_td_max_is_not_positive(informer):
    memory = StateActionMemoryGrid.of(_params(td_max=0.0), informer)
    with pytest.raises(ValueError):
        memory.fit(StateGrid.of(0, 0), ActionGrid.N, value_tar=1.0, learning_rate=0.5)
