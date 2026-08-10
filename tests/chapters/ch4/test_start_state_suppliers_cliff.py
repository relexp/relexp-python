"""New tests for the Cliff Walk scenario's ``StartStateGridSupplierI``
implementations (no direct Java test exists for any of these three; added
per this agent's spec: "state transitions... parameter handling").

Java references (C:\\JavaCode\\relexp-java\\src\\main\\java\\chapters\\ch4\\implem\\cliff_walk\\start_state_suppliers):
* StartStateSupplierCliffXis0RandomY.java -- WIRED into CliffRunnerFactory
  (the runner's actual start-state supplier).
* StartStateSupplierCliffLowerLeft.java -- fixed (0,0), used by
  TestTrainerQLearningCliff (see test_trainer_q_learning_cliff.py), NOT
  wired into the main runner.
* StartStateSupplierCliffRandomNotTerminal.java -- rejection-sampled
  alternative, unused by runner/tests except by name in docs.

IMPORTANT verified-against-Java-source detail for
``StartStateSupplierCliffXis0RandomY`` (ch4-analysis.md section 6 flags
the general "exclusive upper bound" risk; this file pins the EXACT
resulting range after reading RandUtil.getRandomIntNumber's semantics
directly, see core.foundation.util.rand.RandUtil.java):

    int y = RandUtil.getRandomIntNumber(yMinMax.getFirst(), yMinMax.getSecond() - 1);

``getRandomIntNumber(minInclusive, maxExclusive)`` samples ``[minInclusive,
maxExclusive)``. For Cliff, ``yMinMax = (0, 3)``, so the call is
``getRandomIntNumber(0, 3-1=2)`` -> range ``[0, 2)`` -> y drawn from
``{0, 1}`` ONLY -- excluding BOTH y=2 and y=3 (not merely the top row
y=3, as a naive reading of "exclusive upper bound" might suggest). A
literal Python translation must reproduce this exact narrower range
(e.g. ``random.randint(y_min, y_max - 2)``), not the more permissive
``random.randint(y_min, y_max - 1)``.
"""
import pytest

from src.chapters.ch4.implem.cliff_walk.core.environment_cliff import EnvironmentCliff
from src.chapters.ch4.implem.cliff_walk.factory.factory_environment_parameters_cliff import (
    produce,
)
from src.chapters.ch4.implem.cliff_walk.start_state_suppliers import (
    StartStateSupplierCliffLowerLeft,
    StartStateSupplierCliffRandomNotTerminal,
    StartStateSupplierCliffXis0RandomY,
)
from src.core.gridrl.state_grid import StateGrid


@pytest.fixture
def environment():
    return EnvironmentCliff.of(produce())


# ---------------------------------------------------------------------------
# StartStateSupplierCliffLowerLeft (fixed)
# ---------------------------------------------------------------------------


def test_lower_left_supplier_always_returns_0_0():
    supplier = StartStateSupplierCliffLowerLeft.create()
    for _ in range(5):
        assert supplier.get_start_state() == StateGrid.of(0, 0)


def test_lower_left_supplier_environment_name():
    supplier = StartStateSupplierCliffLowerLeft.create()
    assert supplier.environment_name() == "Cliff"


# ---------------------------------------------------------------------------
# StartStateSupplierCliffXis0RandomY (wired into the runner)
# ---------------------------------------------------------------------------


def test_xis0_supplier_environment_name(environment):
    supplier = StartStateSupplierCliffXis0RandomY.of(environment)
    assert supplier.environment_name() == "Cliff"


def test_xis0_supplier_always_returns_x_equal_zero(environment):
    supplier = StartStateSupplierCliffXis0RandomY.of(environment)
    for _ in range(100):
        assert supplier.get_start_state().x == 0


def test_xis0_supplier_y_is_restricted_to_zero_and_one_only(environment):
    """Excludes BOTH y=2 (yMax-1) and y=3 (yMax) -- see module docstring."""
    supplier = StartStateSupplierCliffXis0RandomY.of(environment)
    draws = {supplier.get_start_state().y for _ in range(200)}
    assert draws <= {0, 1}
    assert 2 not in draws
    assert 3 not in draws


def test_xis0_supplier_both_y_values_are_reachable(environment):
    supplier = StartStateSupplierCliffXis0RandomY.of(environment)
    draws = {supplier.get_start_state().y for _ in range(200)}
    assert draws == {0, 1}


# ---------------------------------------------------------------------------
# StartStateSupplierCliffRandomNotTerminal (rejection-sampled)
# ---------------------------------------------------------------------------


def test_random_not_terminal_supplier_environment_name(environment):
    supplier = StartStateSupplierCliffRandomNotTerminal.of(environment)
    assert supplier.environment_name() == "Cliff"


def test_random_not_terminal_supplier_never_returns_a_terminal_state(environment):
    """The sampled x-range (0..8) overlaps the cliff's fail states
    (y=0, x in [1,9]) -- the rejection loop must filter these out, not
    just avoid the (unreachable-by-sampling-range) goal state."""
    supplier = StartStateSupplierCliffRandomNotTerminal.of(environment)
    informer = environment.informer()
    for _ in range(200):
        state = supplier.get_start_state()
        assert informer.is_terminal(state) is False


def test_random_not_terminal_supplier_stays_within_the_sampled_bounds(environment):
    supplier = StartStateSupplierCliffRandomNotTerminal.of(environment)
    for _ in range(100):
        state = supplier.get_start_state()
        assert 0 <= state.x <= 8
        assert 0 <= state.y <= 1
