"""New tests for ``implem.splitting.environment_splitting_mc.EnvironmentSplittingMc``
and its ``splitting_path_adapter`` bridge to chapter 3's grid environment.

Java references:
* chapters.ch5.implem.splitting.EnvironmentSplittingMc
* chapters.ch5.implem.splitting.SplittingPathAdapter
(C:\\JavaCode\\relexp-java\\src\\main\\java\\chapters\\ch5\\implem\\splitting\\EnvironmentSplittingMc.java,
 SplittingPathAdapter.java)

No Java test exists for the splitting implementation (ch5-analysis.md
section 7). Per this agent's spec and section 7's explicit
recommendation: "that stepping through EnvironmentSplittingMc produces
the same result as stepping through chapter 3's EnvironmentSplittingPath
directly, given equivalent state/action conversion". This is chapter 5's
"pure adapter, no new grid mechanics" layer (ch5-analysis.md section 5),
so its correctness is entirely about faithful delegation, not new RL
logic -- these tests confirm that delegation round-trips exactly against
chapter 3's already-tested environment
(tests/chapters/ch3/test_environment_splitting_path.py).

DOCUMENTED JAVA BUG, preserved not "fixed" (ch5-analysis.md section
2/10, CLAUDE.md "report the inconsistency"): the instance method
``EnvironmentSplittingMc.name()`` returns the string literal
``"splitting"`` (lowercase), while the class-level constant
``EnvironmentSplittingMc.NAME`` -- the one every start-state supplier's
``environment_name()`` actually returns -- is ``"Splitting"``
(capitalized). Nothing in ch5 currently cross-checks these two strings
against each other (unlike ch4's
``TrainerGridDependencies.isCorrectEnvironmentNamesForParameters()``),
so this case mismatch is currently inert; it must not be silently
unified by the Python translation.
"""
import pytest

from src.chapters.ch3.factory.environment_parameters_splitting_factory import (
    produce as produce_ch3_parameters,
)
from src.chapters.ch3.implem.environment_splitting_path import (
    EnvironmentSplittingPath,
)
from src.chapters.ch5.implem.splitting.action_splitting_mc import ActionSplittingMc
from src.chapters.ch5.implem.splitting.environment_splitting_mc import (
    EnvironmentSplittingMc,
)
from src.chapters.ch5.implem.splitting.start_state_supplier_most_left_splitting import (
    StartStateSupplierMostLeftSplitting,
)
from src.chapters.ch5.implem.splitting.state_splitting_mc import StateSplittingMc
from src.core.gridrl.action_grid import ActionGrid
from src.core.gridrl.state_grid import StateGrid


@pytest.fixture
def ch3_environment():
    return EnvironmentSplittingPath.of(produce_ch3_parameters())


@pytest.fixture
def ch5_environment():
    return EnvironmentSplittingMc.of(produce_ch3_parameters())


@pytest.mark.parametrize(
    "x, y, action",
    [
        (0, 1, ActionGrid.N),
        (0, 1, ActionGrid.E),
        (0, 1, ActionGrid.S),   # wall-blocked: stays put in ch3
        (2, 1, ActionGrid.N),   # split state
        (2, 1, ActionGrid.S),
        (4, 2, ActionGrid.E),   # coin goal
        (4, 0, ActionGrid.E),   # non-coin goal
    ],
)
def test_step_matches_chapter_3_environment_exactly(ch3_environment, ch5_environment, x, y, action):
    ch3_result = ch3_environment.step(StateGrid.of(x, y), action)
    ch5_result = ch5_environment.step(
        StateSplittingMc.of(x, y), ActionSplittingMc.of(action)
    )
    assert ch5_result.s_next == StateSplittingMc.of(ch3_result.s_next.x, ch3_result.s_next.y)
    assert ch5_result.reward == pytest.approx(ch3_result.reward)
    assert ch5_result.is_fail == ch3_result.is_fail
    assert ch5_result.is_terminal == ch3_result.is_terminal


def test_environment_name_is_lowercase_splitting_despite_the_class_constant_being_capitalized():
    """Documented Java case-mismatch bug -- must be preserved exactly."""
    environment = EnvironmentSplittingMc.of(produce_ch3_parameters())
    assert environment.name() == "splitting"
    assert EnvironmentSplittingMc.NAME == "Splitting"


def test_start_state_supplier_uses_the_capitalized_name_matching_the_class_constant():
    supplier = StartStateSupplierMostLeftSplitting.create()
    assert supplier.environment_name() == "Splitting"
    assert supplier.environment_name() == EnvironmentSplittingMc.NAME
