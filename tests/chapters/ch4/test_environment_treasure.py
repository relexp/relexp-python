"""New tests for the Treasure scenario's environment/informer (no direct
Java test exists in src/test/java/chapters/ch4 -- ch4-analysis.md section
7: "No existing Java test covers Treasure's environment/trainer
directly... a Python test-writer should add basic step/reward/terminal
coverage for EnvironmentTreasure even though there's no literal Java test
to port, per CLAUDE.md's 'add small behavioral tests when useful'").

Java references:
* chapters.ch4.implem.treasure.core.EnvironmentTreasure, InformerTreasure
  (C:\\JavaCode\\relexp-java\\src\\main\\java\\chapters\\ch4\\implem\\treasure\\core\\
   EnvironmentTreasure.java, InformerTreasure.java)
* chapters.ch4.implem.treasure.factory.EnvironmentParametersTreasureFactor
  (.../factory/EnvironmentParametersTreasureFactor.java -- note the Java
  class name typo "Factor", not "Factory"; per ch4-analysis.md section 9
  the Python module is named without the typo:
  environment_parameters_treasure_factory.py)

10x4 grid (x in [0,9], y in [0,3]) with walls, two goal cells with
DIFFERENT rewards (a "small" treasure at (4,0)=10, a "big" treasure at
(9,1)=100 -- via a reward FUNCTION of state, not a constant, unlike
Cliff/Road), and several fail cells. Unlike Cliff/Road, Treasure's
environment WALL-BLOCKS: stepping into a wall cell leaves the agent at
its ORIGINAL position `s`, not the clipped candidate cell
(ch4-analysis.md section 6).
"""
import pytest

from src.chapters.ch4.implem.treasure.core.environment_treasure import EnvironmentTreasure
from src.chapters.ch4.implem.treasure.core.informer_treasure import InformerTreasure
from src.chapters.ch4.implem.treasure.factory.environment_parameters_treasure_factory import (
    produce,
)
from src.core.gridrl.action_grid import ActionGrid
from src.core.gridrl.state_grid import StateGrid


@pytest.fixture
def parameters():
    return produce()


@pytest.fixture
def environment(parameters):
    return EnvironmentTreasure.of(parameters)


@pytest.fixture
def informer(parameters):
    return InformerTreasure.create(parameters)


def test_environment_name(environment):
    assert environment.name() == "Treasure"


def test_wall_cells_are_reported_by_the_informer(informer):
    assert informer.is_wall(StateGrid.of(0, 0)) is True
    assert informer.is_wall(StateGrid.of(9, 0)) is True
    assert informer.is_wall(StateGrid.of(4, 1)) is True
    assert informer.is_wall(StateGrid.of(0, 1)) is False


def test_stepping_into_a_wall_leaves_the_agent_at_its_original_position(environment):
    """From (0,1), S would clip to (0,0) -- but (0,0) is a wall, so the
    environment must fall back to the ORIGINAL state (0,1), not the
    clipped candidate."""
    sr = environment.step(StateGrid.of(0, 1), ActionGrid.S)
    assert sr.s_next == StateGrid.of(0, 1)
    assert sr.is_terminal is False
    assert sr.reward == pytest.approx(-1.0)  # non-terminal -> just reward_move


def test_reaching_the_small_treasure_pays_ten(environment):
    sr = environment.step(StateGrid.of(3, 0), ActionGrid.E)
    assert sr.s_next == StateGrid.of(4, 0)
    assert sr.is_terminal is True
    assert sr.is_fail is False
    assert sr.reward == pytest.approx(10.0 + (-1.0))  # reward_at_goal_pos(4,0) + reward_move


def test_reaching_the_big_treasure_pays_one_hundred(environment):
    sr = environment.step(StateGrid.of(8, 1), ActionGrid.E)
    assert sr.s_next == StateGrid.of(9, 1)
    assert sr.is_terminal is True
    assert sr.is_fail is False
    assert sr.reward == pytest.approx(100.0 + (-1.0))  # reward_at_goal_pos(9,1) + reward_move


def test_stepping_into_a_fail_cell_pays_the_fail_reward(environment):
    sr = environment.step(StateGrid.of(1, 1), ActionGrid.S)
    assert sr.s_next == StateGrid.of(1, 0)
    assert sr.is_terminal is True
    assert sr.is_fail is True
    assert sr.reward == pytest.approx(-100.0 + (-1.0))


def test_ordinary_open_step_only_pays_the_move_reward(environment):
    sr = environment.step(StateGrid.of(2, 1), ActionGrid.E)
    assert sr.is_terminal is False
    assert sr.reward == pytest.approx(-1.0)


def test_reward_at_goal_pos_is_a_function_of_state_not_a_constant(informer):
    """Confirms the per-state reward function shape: 10 at the small
    treasure, 100 at the big treasure -- distinct values from the SAME
    informer, ruling out a translation that hard-codes a single constant
    goal reward (as Cliff/Road correctly do, but Treasure must not)."""
    assert informer.reward_at_terminal_pos(StateGrid.of(4, 0)) == pytest.approx(10.0)
    assert informer.reward_at_terminal_pos(StateGrid.of(9, 1)) == pytest.approx(100.0)


def test_reward_at_terminal_pos_raises_for_a_non_terminal_state(informer):
    with pytest.raises(ValueError):
        informer.reward_at_terminal_pos(StateGrid.of(0, 1))


def test_step_raises_for_an_out_of_bounds_state(environment):
    """All four actions are valid for Treasure (unlike ch3's splitting
    path, which excludes W) -- so the meaningful invalid-input case here
    is an out-of-bounds STATE, not an excluded action."""
    with pytest.raises(ValueError):
        environment.step(StateGrid.of(99, 99), ActionGrid.E)
