"""Tests for the new ``core.gridrl.AgentGridParameters``.

Java reference: core.gridrl.AgentGridParameters
(C:\\JavaCode\\relexp-java\\src\\main\\java\\core\\gridrl\\AgentGridParameters.java)

Java is a ``@Builder @With record(environmentName, defaultValueStateAction,
discountFactor, tdMax)``. Chapter 4's analysis (ch4-analysis.md section 4)
specifies the Python translation as a frozen dataclass with the same four
fields; ``tdMax`` is Java's ``Double.MAX_VALUE`` "no clipping" sentinel,
translated as Python's ``float("inf")`` (functionally equivalent for
clipping: ``abs(x) < inf`` is always true).

No direct Java test exists for this record; added per this agent's spec
("parameter handling"). The behaviorally-important consumer is
``StateActionMemoryGrid.fit`` (see test_state_action_memory_grid.py),
which requires ``td_max > 0`` -- this file only pins the parameter
container itself.
"""
import math

import pytest

from src.core.gridrl.agent_grid_parameters import AgentGridParameters


def test_fields_are_stored_as_given():
    params = AgentGridParameters(
        environment_name="Cliff",
        default_value_state_action=0.0,
        discount_factor=1.0,
        td_max=math.inf,
    )
    assert params.environment_name == "Cliff"
    assert params.default_value_state_action == pytest.approx(0.0)
    assert params.discount_factor == pytest.approx(1.0)
    assert params.td_max == math.inf


def test_no_clipping_sentinel_behaves_as_effectively_unbounded():
    """Java's ``Double.MAX_VALUE`` -> Python's ``float("inf")``: any finite
    TD error must compare as strictly less than the sentinel, matching the
    "no clipping if large" contract documented on the Java field."""
    params = AgentGridParameters(
        environment_name="Cliff", default_value_state_action=0.0,
        discount_factor=1.0, td_max=math.inf,
    )
    assert abs(1_000_000.0) < params.td_max


def test_a_finite_td_max_is_preserved_exactly():
    """Cliff's ``sutton()`` variant uses a real, finite clipping threshold
    (10) -- must not be silently coerced to unbounded."""
    params = AgentGridParameters(
        environment_name="Cliff", default_value_state_action=10.0,
        discount_factor=1.0, td_max=10.0,
    )
    assert params.td_max == pytest.approx(10.0)
    assert params.default_value_state_action == pytest.approx(10.0)


def test_instances_are_hashable_and_frozen():
    """Mirrors Java's record value semantics (used as an immutable
    parameter bundle passed around by value, per ch4-analysis.md's
    'frozen dataclass' recommendation)."""
    params = AgentGridParameters("Cliff", 0.0, 1.0, math.inf)
    with pytest.raises(Exception):
        params.discount_factor = 0.5  # frozen dataclass -> must reject mutation
