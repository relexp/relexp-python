"""Plot smoke tests for chapter 4.

Java references:
* chapters.ch4.plotting.GridEnvironmentPlotter
  (C:\\JavaCode\\relexp-java\\src\\main\\java\\chapters\\ch4\\plotting\\GridEnvironmentPlotter.java)
* core.plotting_rl.chart.GridAgentPlotter, GridPlotHelper
  (.../core/plotting_rl/chart/GridAgentPlotter.java, GridPlotHelper.java)
* core.plotting_rl.progress_plotting.PlotterProgressMeasures
  (.../core/plotting_rl/progress_plotting/PlotterProgressMeasures.java)

Per ch4-analysis.md section 8 (a repo-wide grep found no LATER chapter
actually reuses GridAgentPlotter/GridPlotHelper directly -- chapter 6
builds its own multi-step variant instead) and section 9, this test file
follows the ch2/ch3 precedent of chapter-LOCAL Matplotlib plotting
functions (``src/chapters/ch4/plotting/``) rather than a new
``src/core/plotting`` package -- a judgment call explicitly left to
chapter-converter, but the PROGRESS-MEASURE *recording* stack
(``ProgressMeasures``/``RecorderProgressMeasures``/
``ProgressMeasuresExtractorGrid``) is core regardless (see
tests/core/plotting_rl/progress_plotting/).

Verifies plot MEANING (grid classification, cell text matches source
data, axis labels, rendering does not fail) per this agent's spec, not
exact pixels, using a non-interactive backend.

Expected API (this is the specification the plotting modules must
satisfy, following ch3's StateValueMemoryPlotter precedent of
``get_string_grid()``/``plot(ax=None) -> Axes`` pairs so plot DATA is
testable independent of rendering):

* ``grid_environment_plotter.GridEnvironmentPlotter.of(environment)
  .get_string_grid() -> list[list[str]]`` -- per-cell classification:
  "X" (wall), "T" (terminal, non-fail), "F" (fail), "." (everything
  else) -- Java's ``cellTypeMap`` has NO entry for a state that is both
  wall AND terminal/fail (never happens in this chapter's scenarios), so
  only these four outcomes are exercised. ``.plot(ax=None) -> Axes``
  renders the same grid as a text-annotated heat map.
* ``grid_agent_plotter.GridAgentPlotter.of(dependencies, nof_digits)
  .get_policy_string_grid() -> list[list[str]]`` -- per Java's
  ``isNoDecisionCell = informer.isTerminal(state) || informer.isWall(state)``:
  "." for terminal-OR-wall cells, otherwise
  ``str(agent.choose_action_no_exploration(state))`` (the arrow symbol).
  ``.get_value_string_grid() -> list[list[str]]`` -- same "." rule,
  otherwise ``agent.read_value(state)`` rounded to ``nof_digits`` decimal
  places. Both have ``.plot_policy(ax=None)``/``.plot_values(ax=None) ->
  Axes`` counterparts.
* ``progress_measures_plotter.plot_progress_measure(recorder, measure,
  ax=None) -> Axes`` -- one smoothed RETURN/TD_ERROR curve (Java:
  ``PlotterProgressMeasures.plotAndSave`` windows the raw per-episode
  trajectory into ``N_WINDOWS=10`` points; the exact XChart error-band
  smoothing math is a chapter-converter judgment call to simplify into a
  Matplotlib rolling-window band, per ch4-analysis.md section 8 -- this
  test only pins the OBSERVABLE contract: x-label "Episode", y-label ==
  the measure's description, non-empty plotted data, raises on an empty
  recorder matching Java's ``Preconditions.checkArgument(!recorder.isEmpty(), ...)``).
"""
import io

import matplotlib

matplotlib.use("Agg")

import pytest

from src.chapters.ch4.domain.agent.agent_q_learning_grid import AgentQLearningGrid
from src.chapters.ch4.implem.cliff_walk.core.environment_cliff import EnvironmentCliff
from src.chapters.ch4.implem.cliff_walk.core.informer_cliff import InformerCliff
from src.chapters.ch4.implem.cliff_walk.factory.agent_grid_parameters_factory_cliff import (
    produce_base,
)
from src.chapters.ch4.implem.cliff_walk.factory.factory_environment_parameters_cliff import (
    produce as produce_cliff_parameters,
)
from src.chapters.ch4.implem.treasure.core.environment_treasure import EnvironmentTreasure
from src.chapters.ch4.implem.treasure.factory.environment_parameters_treasure_factory import (
    produce as produce_treasure_parameters,
)
from src.chapters.ch4.plotting.grid_agent_plotter import GridAgentPlotter
from src.chapters.ch4.plotting.grid_environment_plotter import GridEnvironmentPlotter
from src.chapters.ch4.plotting.progress_measures_plotter import plot_progress_measure
from src.core.gridrl.action_grid import ActionGrid
from src.core.gridrl.state_action_grid import StateActionGrid
from src.core.gridrl.state_grid import StateGrid
from src.core.gridrl.trainer_grid_dependencies import TrainerGridDependencies
from src.core.gridrl.trainer_grid_parameters import TrainerGridParameters
from src.core.plotting_rl.progress_plotting.progress_measure_enum import ProgressMeasureEnum
from src.core.plotting_rl.progress_plotting.progress_measures import ProgressMeasures
from src.core.plotting_rl.progress_plotting.recorder_progress_measures import (
    RecorderProgressMeasures,
)


# ---------------------------------------------------------------------------
# GridEnvironmentPlotter (static layout classification)
# ---------------------------------------------------------------------------


@pytest.fixture
def treasure_environment():
    return EnvironmentTreasure.of(produce_treasure_parameters())


def test_grid_environment_plotter_shape_matches_the_grid_bounds(treasure_environment):
    plotter = GridEnvironmentPlotter.of(treasure_environment)
    grid = plotter.get_string_grid()
    assert len(grid) == 4     # nRows = posYMinMax.max + 1
    assert all(len(row) == 10 for row in grid)  # nCols = posXMinMax.max + 1


def test_grid_environment_plotter_classifies_wall_cells(treasure_environment):
    plotter = GridEnvironmentPlotter.of(treasure_environment)
    grid = plotter.get_string_grid()
    assert grid[0][0] == "X"  # (0,0) wall
    assert grid[1][4] == "X"  # (4,1) wall


def test_grid_environment_plotter_classifies_terminal_non_fail_cells(treasure_environment):
    plotter = GridEnvironmentPlotter.of(treasure_environment)
    grid = plotter.get_string_grid()
    assert grid[0][4] == "T"  # (4,0) small treasure goal
    assert grid[1][9] == "T"  # (9,1) big treasure goal


def test_grid_environment_plotter_classifies_fail_cells(treasure_environment):
    plotter = GridEnvironmentPlotter.of(treasure_environment)
    grid = plotter.get_string_grid()
    assert grid[0][1] == "F"  # (1,0) fail
    assert grid[3][7] == "F"  # (7,3) fail


def test_grid_environment_plotter_classifies_ordinary_cells_as_dot(treasure_environment):
    plotter = GridEnvironmentPlotter.of(treasure_environment)
    grid = plotter.get_string_grid()
    assert grid[1][0] == "."  # (0,1) open


def test_grid_environment_plotter_renders_without_raising(treasure_environment):
    plotter = GridEnvironmentPlotter.of(treasure_environment)
    ax = plotter.plot()
    assert ax.figure is not None
    buf = io.BytesIO()
    ax.figure.savefig(buf, format="png")
    assert buf.tell() > 0


# ---------------------------------------------------------------------------
# GridAgentPlotter (policy / state-value heat maps)
# ---------------------------------------------------------------------------


@pytest.fixture
def cliff_dependencies():
    env_params = produce_cliff_parameters()
    informer = InformerCliff.create(env_params)
    environment = EnvironmentCliff.of(env_params)
    agent = AgentQLearningGrid.of(produce_base(), informer)
    # write a couple of deterministic values so the value/policy heat
    # maps have known, non-default content to check against
    agent.memory.write(StateActionGrid.of(StateGrid.of(0, 0), ActionGrid.E), 4.5)
    agent.memory.write(StateActionGrid.of(StateGrid.of(0, 0), ActionGrid.N), -2.0)
    trainer_params = TrainerGridParameters(
        environment_name="Cliff", n_steps_max=10, n_episodes=1, n_steps_horizon=1,
        learning_rate_start_and_end=(0.5, 0.5), prob_random_action_start_and_end=(0.5, 0.5),
        penalty_action_correction=1.0,
    )

    class _FixedStart:
        def environment_name(self):
            return "Cliff"

        def get_start_state(self):
            return StateGrid.of(0, 0)

    return TrainerGridDependencies.of(agent, environment, trainer_params, _FixedStart(), informer)


def test_policy_grid_shows_dot_for_terminal_and_wall_cells(cliff_dependencies):
    plotter = GridAgentPlotter.of(cliff_dependencies, nof_digits=0)
    grid = plotter.get_policy_string_grid()
    assert grid[0][10] == "."  # (10,0), the Cliff goal -- terminal, non-fail


def test_policy_grid_shows_the_greedy_action_arrow_for_an_ordinary_cell(cliff_dependencies):
    plotter = GridAgentPlotter.of(cliff_dependencies, nof_digits=0)
    grid = plotter.get_policy_string_grid()
    # (0,0)'s best written action is E (4.5 > -2.0 > default 0.0 for S/W)
    assert grid[0][0] == str(ActionGrid.E)


def test_value_grid_shows_dot_for_terminal_and_wall_cells(cliff_dependencies):
    plotter = GridAgentPlotter.of(cliff_dependencies, nof_digits=2)
    grid = plotter.get_value_string_grid()
    assert grid[0][10] == "."


def test_value_grid_shows_the_rounded_best_action_value_for_an_ordinary_cell(cliff_dependencies):
    plotter = GridAgentPlotter.of(cliff_dependencies, nof_digits=2)
    grid = plotter.get_value_string_grid()
    assert float(grid[0][0]) == pytest.approx(4.5)  # max(4.5, -2.0, 0.0, 0.0)


def test_policy_and_value_plots_render_without_raising(cliff_dependencies):
    plotter = GridAgentPlotter.of(cliff_dependencies, nof_digits=0)
    ax_policy = plotter.plot_policy()
    ax_values = plotter.plot_values()
    assert ax_policy.figure is not None
    assert ax_values.figure is not None


# ---------------------------------------------------------------------------
# Progress-measures plotting (RETURN / TD_ERROR training curves)
# ---------------------------------------------------------------------------


@pytest.fixture
def recorder_with_data():
    recorder = RecorderProgressMeasures.empty()
    for i in range(30):
        recorder.add(ProgressMeasures(
            sum_rewards=-30.0 + i, n_steps=10, td_error=5.0 / (i + 1), td_best_action=1.0))
    return recorder


def test_plot_progress_measure_raises_for_an_empty_recorder():
    empty_recorder = RecorderProgressMeasures.empty()
    with pytest.raises(ValueError):
        plot_progress_measure(empty_recorder, ProgressMeasureEnum.RETURN)


def test_plot_progress_measure_x_axis_is_labeled_episode(recorder_with_data):
    ax = plot_progress_measure(recorder_with_data, ProgressMeasureEnum.RETURN)
    assert ax.get_xlabel() == "Episode"


def test_plot_progress_measure_y_axis_uses_the_measures_description(recorder_with_data):
    ax = plot_progress_measure(recorder_with_data, ProgressMeasureEnum.TD_ERROR)
    assert ax.get_ylabel() == "TD error"


def test_plot_progress_measure_produces_non_empty_plotted_data(recorder_with_data):
    ax = plot_progress_measure(recorder_with_data, ProgressMeasureEnum.RETURN)
    assert ax.figure is not None
    has_data = bool(ax.lines) or bool(ax.collections)
    assert has_data


def test_plot_progress_measure_renders_without_raising(recorder_with_data):
    ax = plot_progress_measure(recorder_with_data, ProgressMeasureEnum.RETURN)
    buf = io.BytesIO()
    ax.figure.savefig(buf, format="png")
    assert buf.tell() > 0
