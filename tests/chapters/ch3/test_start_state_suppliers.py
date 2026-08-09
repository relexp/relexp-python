"""Tests for chapter 3's two ``StartStateSupplierGridI`` implementations.

Java reference:
chapters.ch3.implem.splitting_path_problem.StartStateSupplierGridRandomSplitting,
StartStateSupplierGridMostLeftSplitting
(C:\\JavaCode\\relexp-java\\src\\main\\java\\chapters\\ch3\\implem\\splitting_path_problem\\
 StartStateSupplierGridRandomSplitting.java, StartStateSupplierGridMostLeftSplitting.java)

No direct Java test exists for either supplier; added per this agent's
spec ("state transitions... failure to reset episodes" and "parameter
handling").

* ``StartStateSupplierGridRandomSplitting`` -- picks uniformly at random
  from ALL valid non-wall states (statesExceptSplit union the split state
  itself, via ``InformerSplitting.getAllStates()``). This is the supplier
  actually wired into ``RunnerPolicyEvaluatorSplittingPath`` /
  ``EvaluatorDependenciesFactory``. ch3-analysis.md section 6/10 notes
  the Java implementation wastefully rebuilds the parameters/informer on
  EVERY call rather than caching them once -- flagged there as
  "presumably Java implementation laziness... a Python translator may
  reasonably simplify this... but should note the deviation" (not a
  behavior this test enforces one way or the other; only the resulting
  distribution of returned states is tested).
* ``StartStateSupplierGridMostLeftSplitting`` -- always returns the fixed
  state (0,1). NOT wired into the runner (Java code comment: "will not
  work, only fitted from start state") -- present as a documented
  alternative only. This test exists to confirm the class itself behaves
  correctly in isolation, not to claim it is used by the default runner
  (see test_runner_smoke.py, which exercises the actually-wired random
  supplier).
"""
from src.chapters.ch3.implem.start_state_suppliers import (
    StartStateSupplierGridMostLeftSplitting,
    StartStateSupplierGridRandomSplitting,
)
from src.chapters.ch3.implem.informer_splitting import InformerSplitting
from src.chapters.ch3.factory.environment_parameters_splitting_factory import produce
from src.core.gridrl.state_grid import StateGrid


def test_most_left_supplier_always_returns_0_1():
    supplier = StartStateSupplierGridMostLeftSplitting.create()
    for _ in range(5):
        assert supplier.get_start_state() == StateGrid.of(0, 1)


def test_most_left_supplier_environment_name():
    supplier = StartStateSupplierGridMostLeftSplitting.create()
    assert supplier.environment_name() == "SplittingPath"


def test_random_supplier_environment_name():
    supplier = StartStateSupplierGridRandomSplitting.create()
    assert supplier.environment_name() == "SplittingPath"


def test_random_supplier_always_returns_a_valid_non_wall_state():
    supplier = StartStateSupplierGridRandomSplitting.create()
    valid_states = InformerSplitting.create(produce()).get_all_states()
    for _ in range(100):
        assert supplier.get_start_state() in valid_states


def test_random_supplier_can_return_the_split_state():
    """The split state (2,1) is included in getAllStates()'s union, so it
    must be a reachable draw -- not accidentally excluded by an
    off-by-one in the union logic."""
    supplier = StartStateSupplierGridRandomSplitting.create()
    draws = {supplier.get_start_state() for _ in range(300)}
    assert StateGrid.of(2, 1) in draws


def test_random_supplier_eventually_covers_all_valid_states():
    """Over enough draws every valid non-wall state should appear at
    least once -- catches a supplier that only samples a strict subset
    (e.g. forgetting the split state, or only sampling statesExceptSplit
    on one side of the corridor)."""
    supplier = StartStateSupplierGridRandomSplitting.create()
    valid_states = InformerSplitting.create(produce()).get_all_states()
    draws = {supplier.get_start_state() for _ in range(500)}
    assert draws == set(valid_states)
