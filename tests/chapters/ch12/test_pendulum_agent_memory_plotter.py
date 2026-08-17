"""Plot smoke tests for chapters.ch12's ``PendulumAgentMemoryPlotter`` --
the 2 policy/value heat maps over the (theta, angular speed) state space.

Java reference: chapters.ch12.plotting_invpend.PendulumAgentMemoryPlotter
(C:\\JavaCode\\relexp-java\\src\\main\\java\\chapters\\ch12\\plotting_invpend\\PendulumAgentMemoryPlotter.java).
No Java test exists (ch12-analysis.md section 7/8).

Grid: ``N_COL_ROWS_HEAT_MAP=50`` x 50 over ``(theta in
pendulum_parameters.theta_space(50), spd in
pendulum_parameters.narrow_spd_space(50))`` -- NOTE ``narrow_spd_space``
is ``[-angle_speed_max/4, angle_speed_max/4]``, a QUARTER-WIDTH window
around 0, not the full speed range (ch12-analysis.md section 8). Axis
labels are the REVERSE of the data array's ``[theta_idx][spd_idx]``
indexing: x-axis = "Angular speed (deg/s)", y-axis = "Theta (deg)" (same
convention as chapter 11's lunar heat maps).

Series:

1. Torque map: the agent's CHOSEN action's torque
   (``agent.choose_action_no_exploration(state).torque``) at each cell --
   a discretized policy map. Legend SHOWN.
2. Value map: ``max_a Q(s,a) * 100`` at each cell (note the x100 scale
   factor baked in, per Java). Legend NOT shown.

Assumed module paths: ``src/chapters/ch12/plotting/pendulum_agent_memory_plotter.py``
(``compute_grid_data(func, pendulum_parameters, n=50) -> tuple[list[float],
list[float], list[list[float]]]`` -- pure data-generation helper, in the
same spirit as chapter 11's ``heat_maps_agent_plotter.compute_grid_data``
-- returns ``(theta_list, spd_list, data)`` with ``data[theta_idx][spd_idx]``;
``plot_heat_maps(dependencies, n=50) -> tuple[Axes, Axes]`` -- (torque_ax,
value_ax)).
"""
import matplotlib

matplotlib.use("Agg")

import pytest

from src.chapters.ch12.domain.inv_pendulum.environment.state_pendulum import StatePendulum
from src.chapters.ch12.factory.trainer_dependencies_factory import create_for_test
from src.chapters.ch12.plotting.pendulum_agent_memory_plotter import compute_grid_data, plot_heat_maps


@pytest.fixture
def dependencies():
    return create_for_test()


def test_compute_grid_data_shape_matches_requested_grid_size(dependencies):
    n = 5
    pp = dependencies.environment.parameters
    theta_list, spd_list, data = compute_grid_data(
        lambda s: dependencies.agent.choose_action_no_exploration(s).torque, pp, n)

    assert len(theta_list) == n
    assert len(spd_list) == n
    assert len(data) == n
    assert len(data[0]) == n


def test_compute_grid_data_matches_direct_agent_reads(dependencies):
    n = 4
    pp = dependencies.environment.parameters
    theta_list, spd_list, data = compute_grid_data(
        lambda s: dependencies.agent.choose_action_no_exploration(s).torque, pp, n)

    theta0, spd0 = theta_list[0], spd_list[0]
    expected = dependencies.agent.choose_action_no_exploration(StatePendulum.of_start(theta0, spd0)).torque
    assert data[0][0] == pytest.approx(expected)


def test_compute_grid_data_uses_the_narrow_quarter_width_speed_range(dependencies):
    """narrow_spd_space is a QUARTER-width window around 0, not the full
    angular-speed range -- this pins that the heat-map helper uses the
    narrow (not full) speed space."""
    n = 10
    pp = dependencies.environment.parameters
    _theta_list, spd_list, _data = compute_grid_data(lambda s: 0.0, pp, n)

    assert max(spd_list) <= pp.angle_speed_max / 4 + 1e-9
    assert min(spd_list) >= -pp.angle_speed_max / 4 - 1e-9


def test_plot_heat_maps_returns_two_axes_with_expected_labels_and_titles(dependencies):
    torque_ax, value_ax = plot_heat_maps(dependencies, n=5)

    for ax in (torque_ax, value_ax):
        assert ax.get_xlabel() == "Angular speed (deg/s)"
        assert ax.get_ylabel() == "Theta (deg)"

    assert "Torque" in torque_ax.get_title()
    assert value_ax.get_title() == "Value"


def test_plot_heat_maps_only_the_torque_map_shows_a_legend(dependencies):
    torque_ax, value_ax = plot_heat_maps(dependencies, n=5)
    assert torque_ax.get_legend() is not None
    assert value_ax.get_legend() is None
