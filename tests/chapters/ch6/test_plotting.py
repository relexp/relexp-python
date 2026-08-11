"""Plot smoke tests for chapter 6.

Java references:
* chapters.ch6.plotting.GridAgentPlotterMultiStep
  (C:\\JavaCode\\relexp-java\\src\\main\\java\\chapters\\ch6\\plotting\\GridAgentPlotterMultiStep.java)
* Java's XChart-based error-band plotting for
  RunnerTrainerStatePredictorSplitting /
  RunnerPlotErrorState10VersusNstepsAndLearningRateSplitting
  (core.plotting_core.plotting_2d.ErrorBandCreator,
  core.plotting_rl.progress_plotting.ErrorBandSaverAndPlotter -- Java/XChart-only,
  not translated per ch6-analysis.md section 4/8)

No dedicated Java unit-test class exists for either (both are only
exercised by running the full runners). Per CLAUDE.md and this agent's
spec, verifies plot MEANING (grid classification, cell text matches
source data, axis labels, band data matches supplied means/stds,
rendering doesn't fail) using a non-interactive Matplotlib backend, not
exact pixels -- following the established precedent from
tests/chapters/ch4/test_plotting.py and tests/chapters/ch5/test_plotting.py.

Expected Python shape (this is the specification the plotting modules
must satisfy):

* ``chapters.ch6.plotting.grid_agent_plotter_multi_step.GridAgentPlotterMultiStep.of(
  dependencies, nof_digits)`` -- a thin adapter over the SAME
  grid/heat-map rendering as chapter 4's ``GridAgentPlotter``
  (ch6-analysis.md section 8), differing ONLY in which agent methods it
  reads through: ``agent.read(state)`` (ch6's ``AgentGridMultiStepI``
  state-only overload) instead of ch4's ``agent.read_value(state)`` --
  ``choose_action_no_exploration`` is named identically on both agent
  interfaces, so no adapter is needed there. Same "." for
  terminal-or-wall-cells rule, ``.get_policy_string_grid()``/
  ``.get_value_string_grid() -> list[list[str]]``,
  ``.plot_policy(ax=None)``/``.plot_values(ax=None) -> Axes``.
* ``chapters.ch6.plotting.error_band_plotter.plot_error_band(
  ax, x_values, means, stds, label=None) -> Axes`` -- one line at
  ``y=means`` vs. ``x=x_values``, with a ``fill_between`` band spanning
  ``[means-stds, means+stds]`` (ch6-analysis.md section 8, used by both
  the state-predictor-vs-horizon sweep [no legend, single series] and the
  return-vs-horizon-and-learning-rate sweep [legend, one series per
  learning rate]).
"""
import io

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pytest

from src.chapters.ch3.factory.environment_parameters_splitting_factory import (
    produce as produce_splitting_parameters,
)
from src.chapters.ch3.implem.environment_splitting_path import EnvironmentSplittingPath
from src.chapters.ch6.domain.trainer_dep.trainer_dependencies_multi_step import (
    TrainerDependenciesMultiStep,
    TrainerParametersMultiStepGrid,
)
from src.chapters.ch6.implem.factory.agent_factory import learn_best_action_splitting
from src.chapters.ch6.implem.splitting.start_state_supplier import (
    StartStateGridSupplierMostLeftSplitting,
)
from src.chapters.ch6.plotting.error_band_plotter import plot_error_band
from src.chapters.ch6.plotting.grid_agent_plotter_multi_step import GridAgentPlotterMultiStep
from src.core.gridrl.action_grid import ActionGrid
from src.core.gridrl.state_action_grid import StateActionGrid
from src.core.gridrl.state_grid import StateGrid

# ---------------------------------------------------------------------------
# GridAgentPlotterMultiStep (policy / state-value heat maps)
# ---------------------------------------------------------------------------


def _trainer_parameters():
    return TrainerParametersMultiStepGrid(
        n_steps_max=100, n_episodes=1, gamma=1.0,
        learning_rate_start_and_end=(0.1, 0.1),
        prob_random_action_start_and_end=(0.1, 0.1),
        backup_horizon=1,
    )


@pytest.fixture
def splitting_dependencies():
    grid_parameters = produce_splitting_parameters()
    agent = learn_best_action_splitting(grid_parameters)
    environment = EnvironmentSplittingPath.of(grid_parameters)
    # write a couple of deterministic values so the value/policy heat maps
    # have known, non-default content to check against
    agent.get_memory().write(StateActionGrid.of(StateGrid.of(0, 1), ActionGrid.E), 4.5)
    agent.get_memory().write(StateActionGrid.of(StateGrid.of(0, 1), ActionGrid.N), -2.0)
    return TrainerDependenciesMultiStep.of(
        agent, environment, _trainer_parameters(), StartStateGridSupplierMostLeftSplitting.create(),
    )


def test_policy_grid_shows_dot_for_terminal_and_wall_cells(splitting_dependencies):
    plotter = GridAgentPlotterMultiStep.of(splitting_dependencies, nof_digits=0)
    grid = plotter.get_policy_string_grid()
    assert grid[2][5] == "."  # (5,2), a splitting-path goal -- terminal, non-fail


def test_policy_grid_shows_the_greedy_action_arrow_for_an_ordinary_cell(splitting_dependencies):
    plotter = GridAgentPlotterMultiStep.of(splitting_dependencies, nof_digits=0)
    grid = plotter.get_policy_string_grid()
    # (0,1)'s best written action is E (4.5 > -2.0 > default 0.0 for S)
    assert grid[1][0] == str(ActionGrid.E)


def test_value_grid_shows_dot_for_terminal_and_wall_cells(splitting_dependencies):
    plotter = GridAgentPlotterMultiStep.of(splitting_dependencies, nof_digits=2)
    grid = plotter.get_value_string_grid()
    assert grid[2][5] == "."


def test_value_grid_shows_the_rounded_greedy_actions_value_for_an_ordinary_cell(splitting_dependencies):
    """Uses ``agent.read(state)`` (the greedy-action value), matching
    ``AgentGridMultiStepLearnerPolicySplitting.read(StateGrid)`` -- NOT
    ``read_value``, which ch6 agents do not implement."""
    plotter = GridAgentPlotterMultiStep.of(splitting_dependencies, nof_digits=2)
    grid = plotter.get_value_string_grid()
    assert float(grid[1][0]) == pytest.approx(4.5)


def test_policy_and_value_plots_render_without_raising(splitting_dependencies):
    plotter = GridAgentPlotterMultiStep.of(splitting_dependencies, nof_digits=0)
    ax_policy = plotter.plot_policy()
    ax_values = plotter.plot_values()
    assert ax_policy.figure is not None
    assert ax_values.figure is not None
    buf = io.BytesIO()
    ax_values.figure.savefig(buf, format="png")
    assert buf.tell() > 0


# ---------------------------------------------------------------------------
# error_band_plotter.plot_error_band
#
# ch6-analysis.md section 8's suggested signature takes ``ax`` as a
# REQUIRED first positional argument (not an optional ``ax=None`` like
# most other plotting helpers in this repo) -- deliberately, since its
# purpose is to let a caller plot several bands (one per learning rate,
# for example) onto ONE shared, caller-owned axes across a sweep loop.
# ---------------------------------------------------------------------------

X_VALUES = [1, 2, 3, 4, 5]
MEANS = [0.5, 0.7, 0.85, 0.92, 0.95]
STDS = [0.3, 0.2, 0.1, 0.05, 0.03]


@pytest.fixture
def ax():
    _, axes = plt.subplots()
    return axes


def test_error_band_line_data_matches_the_supplied_means(ax):
    returned = plot_error_band(ax, X_VALUES, MEANS, STDS)
    assert returned is ax
    assert len(ax.lines) == 1
    assert list(ax.lines[0].get_xdata()) == pytest.approx(X_VALUES)
    assert list(ax.lines[0].get_ydata()) == pytest.approx(MEANS)


def test_error_band_fill_spans_mean_minus_and_plus_std(ax):
    plot_error_band(ax, X_VALUES, MEANS, STDS)
    assert len(ax.collections) == 1
    polygon = ax.collections[0]
    vertices = polygon.get_paths()[0].vertices
    y_values = vertices[:, 1]
    expected_low = [m - s for m, s in zip(MEANS, STDS)]
    expected_high = [m + s for m, s in zip(MEANS, STDS)]
    assert min(y_values) == pytest.approx(min(expected_low), abs=1e-6)
    assert max(y_values) == pytest.approx(max(expected_high), abs=1e-6)


def test_error_band_with_no_label_produces_no_legend(ax):
    plot_error_band(ax, X_VALUES, MEANS, STDS)
    assert ax.get_legend() is None


def test_error_band_with_a_label_is_shown_in_the_legend_when_requested(ax):
    plot_error_band(ax, X_VALUES, MEANS, STDS, label="0.1")
    ax.legend()
    legend = ax.get_legend()
    assert legend is not None
    assert [t.get_text() for t in legend.get_texts()] == ["0.1"]


def test_error_band_supports_multiple_series_on_the_same_shared_axes(ax):
    """The learning-rate sweep plots one error band per learning rate on
    a SHARED axes (ch6-analysis.md section 8) -- confirm two calls onto
    the SAME ``ax`` accumulate two independent lines/bands rather than
    each call replacing the previous one."""
    plot_error_band(ax, X_VALUES, MEANS, STDS, label="0.1")
    plot_error_band(ax, X_VALUES, [m * 0.9 for m in MEANS], STDS, label="0.01")
    assert len(ax.lines) == 2
    assert len(ax.collections) == 2


def test_error_band_renders_without_raising(ax):
    plot_error_band(ax, X_VALUES, MEANS, STDS, label="series")
    buf = io.BytesIO()
    ax.figure.savefig(buf, format="png")
    assert buf.tell() > 0
