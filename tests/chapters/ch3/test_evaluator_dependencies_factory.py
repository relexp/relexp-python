"""Tests for chapter 3's ``EvaluatorDependenciesFactory``.

Java reference: chapters.ch3.factory.EvaluatorDependenciesFactory
(C:\\JavaCode\\relexp-java\\src\\main\\java\\chapters\\ch3\\factory\\EvaluatorDependenciesFactory.java)

No direct Java test exists; added per this agent's spec ("parameter
handling... learning-rate behavior... discount-factor behavior").

CRITICAL BEHAVIOR TO PRESERVE (ch3-analysis.md section 6/10, "risk:
effectively-constant learning rate is easy to mistranslate as a bug"):
Java hard-codes ``LEARNING_RATE = Pair.create(0.01, 0.01)`` -- start
EQUALS end -- so ``LogarithmicDecay(0.01, 0.01, nFits)`` degenerates to a
CONSTANT 0.01 learning rate across the whole run, despite being wrapped
in a class that supports real decay. This must be preserved exactly, not
"fixed" to actually decay. ``DISCOUNT_FACTOR = 1.0`` (undiscounted).

Also verifies wiring: memory starts as a zero-default, empty
``StateValueMemoryGrid`` (``StateValueMemoryGrid.createZeroDefault()``);
the ACTIVE (wired-in) start-state supplier is the random one
(``StartStateSupplierGridRandomSplitting``), not the fixed "most-left"
alternative (see ch3-analysis.md section 6: "Preserve this as a
documented alternative, not the active path"); ``error_list`` starts
empty; ``n_fits`` matches the factory argument.
"""
import pytest

from src.chapters.ch3.factory.evaluator_dependencies_factory import produce
from src.core.gridrl.state_grid import StateGrid


@pytest.fixture
def dependencies():
    return produce(n_fits=50)


def test_n_fits_matches_argument(dependencies):
    assert dependencies.n_fits == 50


def test_discount_factor_is_undiscounted(dependencies):
    assert dependencies.discount_factor == pytest.approx(1.0)


def test_learning_rate_is_a_constant_point_zero_one_schedule(dependencies):
    """start == end == 0.01 -> LogarithmicDecay degenerates to a constant;
    must NOT actually decay despite wrapping a decay-capable class."""
    for t in (0, 1, 10, 25, 49):
        assert dependencies.learning_rate.calc_out(t) == pytest.approx(0.01)


def test_memory_starts_empty_with_zero_default(dependencies):
    assert dependencies.memory.is_empty()
    assert dependencies.memory.read(StateGrid.of(0, 1)) == pytest.approx(0.0)


def test_error_list_starts_empty(dependencies):
    assert dependencies.error_list == []


def test_start_state_supplier_is_the_random_one_not_the_fixed_one(dependencies):
    """The runner wires in StartStateSupplierGridRandomSplitting, NOT
    StartStateSupplierGridMostLeftSplitting -- confirmed here by checking
    the supplier actually produces varied states, since a fixed-(0,1)
    supplier would fail this (see ch3-analysis.md: using the fixed
    supplier 'will not work, only fitted from start state')."""
    draws = {dependencies.start_state_supplier.get_start_state() for _ in range(100)}
    assert len(draws) > 1
