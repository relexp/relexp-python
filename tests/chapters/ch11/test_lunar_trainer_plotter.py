"""Plot smoke tests for chapters.ch11's ``LunarTrainerPlotter`` /
``PlotterHeatMapsAgent`` -- training-progress line charts plus the three
force/acceleration/value heat maps over the (position, speed) state
space.

Java references (C:\\JavaCode\\relexp-java\\src\\main\\java\\chapters\\ch11\\plotting\\):
LunarTrainerPlotter.java, PlotterHeatMapsAgent.java. Neither has a Java
test (ch11-analysis.md section 7); added per CLAUDE.md ("Plot tests
should verify plot meaning and data, not exact pixels") and this agent's
spec.

Per ch11-analysis.md section 8: the 4 progress charts are
RETURN/STD_ACTOR/TD_BEST_ACTION/GRADIENT_ACTOR_MEAN (episode index on the
x-axis), delegating to the already-ported
``core.plotting_rl.error_band_moving_average``. The 3 heat maps all share
axes x=Speed (m/s), y=Position (m) over a 50x50 ``(y_space, spd_space)``
grid -- NOTE the axis labeling is the reverse of the data-array indexing
(``data[y_index][spd_index]``, but chart x/y are speed/position) -- and
plot: (1) Force = the actor's MEAN action at each cell, (2) Acceleration
= ``environment.acceleration(that same mean force)``, (3) Value = the
critic's read at each cell. A non-interactive Matplotlib backend is used
so these run headless.

Assumed module paths: ``src/chapters/ch11/plotting/lunar_trainer_plotter.py``
(``plot_progress_measures(recorder, n_windows=10) -> list[Axes]`` for the
4 line charts; ``plot(trainer, dependencies, n_windows=10) ->
(list[Axes], tuple[Axes, Axes, Axes])`` combining both),
``src/chapters/ch11/plotting/heat_maps_agent_plotter.py``
(``compute_grid_data(func, env_parameters, n=50) -> (y_list, spd_list,
data)`` -- a pure data-generation helper, tested directly for
data-correspondence rather than reaching into Matplotlib internals --
and ``plot_heat_maps(dependencies, n=50) -> (force_ax, acceleration_ax,
value_ax)``).
"""
import matplotlib

matplotlib.use("Agg")

import pytest

from src.chapters.ch11.domain.agent.agent_lunar import AgentLunar
from src.chapters.ch11.domain.environment.environment_lunar import EnvironmentLunar
from src.chapters.ch11.domain.environment.start_state_suppliers import (
    StartStateSupplierRandomHeightZeroSpeed,
)
from src.chapters.ch11.domain.environment.state_lunar import StateLunar
from src.chapters.ch11.domain.trainer.trainer_dependencies_lunar import TrainerDependencies
from src.chapters.ch11.domain.trainer.trainer_lunar_multi_step import TrainerLunarMultiStep
from src.chapters.ch11.factory.lunar_agent_params_factory import new_default as new_default_agent_params
from src.chapters.ch11.factory.lunar_env_params_factory import produce_default as produce_default_env
from src.chapters.ch11.factory.trainer_params_factory import new_default as new_default_trainer_params
from src.chapters.ch11.plotting.heat_maps_agent_plotter import compute_grid_data, plot_heat_maps
from src.chapters.ch11.plotting.lunar_trainer_plotter import plot_progress_measures

import dataclasses


@pytest.fixture
def dependencies():
    ep = produce_default_env()
    ap = new_default_agent_params(ep)
    tp = dataclasses.replace(new_default_trainer_params(), n_episodes=5, n_steps_max=10)
    return TrainerDependencies(
        agent=AgentLunar.zero_weights(ap, tp, ep),
        environment=EnvironmentLunar.create_default(),
        trainer_parameters=tp,
        start_state_supplier=StartStateSupplierRandomHeightZeroSpeed.create(ep),
    )


@pytest.fixture
def trained_recorder(dependencies):
    trainer = TrainerLunarMultiStep.of(dependencies)
    trainer.train()
    return trainer.recorder


# ---------------------------------------------------------------------------
# Progress curves
# ---------------------------------------------------------------------------


def test_plot_progress_measures_returns_four_axes(trained_recorder):
    axes = plot_progress_measures(trained_recorder, n_windows=2)
    assert len(axes) == 4


def test_plot_progress_measures_x_axis_is_episode(trained_recorder):
    axes = plot_progress_measures(trained_recorder, n_windows=2)
    for ax in axes:
        assert ax.get_xlabel() == "Episode"


def test_plot_progress_measures_y_labels_match_the_four_measures(trained_recorder):
    axes = plot_progress_measures(trained_recorder, n_windows=2)
    y_labels = {ax.get_ylabel() for ax in axes}
    assert y_labels == {"Return", "Standard dev. actor", "TD error", "Gradient actor mean"}


# ---------------------------------------------------------------------------
# Heat maps -- data-correspondence via the pure compute_grid_data helper
# ---------------------------------------------------------------------------


def test_compute_grid_data_matches_direct_agent_reads(dependencies):
    agent = dependencies.agent
    n = 4
    y_list, spd_list, data = compute_grid_data(lambda s: agent.read_critic(s), dependencies.environment.parameters, n)

    assert len(y_list) == n
    assert len(spd_list) == n
    assert len(data) == n
    assert len(data[0]) == n

    y0, spd0 = y_list[0], spd_list[0]
    assert data[0][0] == pytest.approx(agent.read_critic(StateLunar.of(y0, spd0)))


def test_compute_grid_data_acceleration_matches_environment_directly(dependencies):
    agent = dependencies.agent
    env = dependencies.environment
    n = 4
    y_list, spd_list, data = compute_grid_data(
        lambda s: env.acceleration(agent.read_actor(s).mean), dependencies.environment.parameters, n)

    y0, spd0 = y_list[-1], spd_list[-1]
    state = StateLunar.of(y0, spd0)
    expected = env.acceleration(agent.read_actor(state).mean)
    assert data[-1][-1] == pytest.approx(expected)


def test_plot_heat_maps_returns_three_axes_with_expected_labels_and_titles(dependencies):
    force_ax, accel_ax, value_ax = plot_heat_maps(dependencies, n=5)

    for ax in (force_ax, accel_ax, value_ax):
        assert ax.get_xlabel() == "Speed (m/s)"
        assert ax.get_ylabel() == "Position (m)"

    assert force_ax.get_title() == "Force"
    assert accel_ax.get_title() == "Acceleration"
    assert value_ax.get_title() == "Value"
