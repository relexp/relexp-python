"""Plot smoke tests for chapter 8.

Java references:
* chapters.ch8.plotting.ErrorBandPlotterParking / TrainerPlotter
* chapters.ch8.plotting.AgentParkingMemoryHeatMapPlotter
* chapters.ch8.plotting.AgentParkingMemoryCurvePlotter
(C:\\JavaCode\\relexp-java\\src\\main\\java\\chapters\\ch8\\plotting\\).

Per CLAUDE.md ("Translate what the Java plot represents, not the API of
XChart...") and this agent's spec ("Do not compare exact pixels... use a
non-interactive Matplotlib backend"), these are smoke tests over
meaningful plot properties (labels, series count/identity, data
correspondence), not pixel comparisons.

ch8-analysis.md section 8/9 notes worth encoding as assertions here:

* The error-band plot ("moving-average-based", NOT the bucketed mean/std
  band used elsewhere in the codebase -- see
  ``src/core/gadget/math/moving_average.py``) produces one point per
  ORIGINAL data point (per step), not one point per window.
* Heat maps use fee on the y-axis (2 rows) and occupancy 0..n_spots-1 on
  the x-axis (EXCLUDES the fully-occupied cell -- ch8-analysis.md section
  2, deliberately asymmetric vs. AgentMemoryFactory's inclusive
  0..n_spots fixture range).
* The accept-advantage curve plots ``Q(ACCEPT) - Q(REJECT)`` per fee,
  read directly from memory. DEVIATION from Java (documented per
  ch8-analysis.md section 2/8's own recommendation): Java explicitly
  DISABLES its legend despite plotting two series, distinguishing them
  only by line color -- this Python port adds a legend for clarity
  (matplotlib defaults differ from XChart, and an unlabeled two-color
  line chart is materially less readable without book-page context).
"""
import io

import matplotlib

matplotlib.use("Agg")

import pytest

from src.chapters.ch8.domain.environment import start_state_supplier
from src.chapters.ch8.domain.environment.fee_enum import FeeEnum
from src.core.gadget.cond.counter import Counter
from src.chapters.ch8.factory import (
    agent_memory_factory,
    agent_parking_parameters_factory,
    parking_parameters_factory,
    trainer_dep_factory,
    trainer_parameters_factory,
)
from src.chapters.ch8.plotting import error_band_plotter_parking
from src.chapters.ch8.plotting.agent_parking_memory_curve_plotter import plot_accept_advantage
from src.chapters.ch8.plotting.agent_parking_memory_heat_map_plotter import plot_memory
from src.chapters.ch8.plotting.measures_parking_training_enum import MeasuresParkingTrainingEnum
from src.chapters.ch8.plotting.recorder_trainer_parking import RecorderTrainerParking
from src.chapters.ch8.plotting.measures_parking_training import MeasuresParkingTraining


# ---------------------------------------------------------------------------
# error_band_plotter_parking
# ---------------------------------------------------------------------------


@pytest.fixture
def training_recorder():
    recorder = RecorderTrainerParking.empty()
    for i in range(200):
        recorder.add(MeasuresParkingTraining(
            step=float(i), sum_rewards=float(i), reward_average=0.01 * i, n_occup_avg=2.0 + 0.01 * i))
    return recorder


def test_plot_error_band_parking_raises_for_an_empty_recorder():
    empty_recorder = RecorderTrainerParking.empty()
    with pytest.raises(ValueError):
        error_band_plotter_parking.plot_error_band_parking(empty_recorder, MeasuresParkingTrainingEnum.REWARD_AVG)


def test_plot_error_band_parking_x_axis_is_labeled_step(training_recorder):
    ax = error_band_plotter_parking.plot_error_band_parking(training_recorder, MeasuresParkingTrainingEnum.REWARD_AVG)
    assert ax.get_xlabel() == "Step"


def test_plot_error_band_parking_y_axis_uses_the_measures_description(training_recorder):
    ax = error_band_plotter_parking.plot_error_band_parking(training_recorder, MeasuresParkingTrainingEnum.NOCCUP_AVG)
    assert ax.get_ylabel() == "Average n. occup"


def test_plot_error_band_parking_has_one_plotted_point_per_original_data_point(training_recorder):
    """The moving-average filtering preserves input length (unlike the
    bucketed mean/std windowing used elsewhere in the codebase)."""
    ax = error_band_plotter_parking.plot_error_band_parking(training_recorder, MeasuresParkingTrainingEnum.REWARD_AVG)
    assert len(ax.lines[0].get_xdata()) == len(training_recorder.measures_list)


def test_plot_error_band_parking_renders_without_raising(training_recorder):
    ax = error_band_plotter_parking.plot_error_band_parking(training_recorder, MeasuresParkingTrainingEnum.REWARD_AVG)
    buf = io.BytesIO()
    ax.figure.savefig(buf, format="png")
    assert buf.tell() > 0


def test_plot_train_evolution_plots_reward_avg_and_noccup_avg_not_return_or_step(training_recorder):
    """ch8-analysis.md section 8: the runner's TrainerPlotter-equivalent
    only ever plots REWARD_AVG and NOCCUP_AVG -- RETURN and STEP exist as
    enum members but are never actually plotted."""

    class _FakeTrainer:
        recorder = training_recorder

    axes = error_band_plotter_parking.plot_train_evolution(_FakeTrainer())
    assert len(axes) == 2
    y_labels = {ax.get_ylabel() for ax in axes}
    assert y_labels == {"Average reward", "Average n. occup"}


# ---------------------------------------------------------------------------
# agent_parking_memory_heat_map_plotter
# ---------------------------------------------------------------------------


@pytest.fixture
def trained_dependencies():
    env_par = parking_parameters_factory.for_test()
    agent_par = agent_parking_parameters_factory.for_test()
    tp = trainer_parameters_factory.for_running()
    start_sup = start_state_supplier.of_defined(0, FeeEnum.NotCharging)
    dependencies = trainer_dep_factory.get_trainer_dependencies_parking(agent_par, env_par, tp, start_sup)
    agent_memory_factory.fill_memory(env_par, Counter.empty(), dependencies.agent.memory)
    return dependencies


def test_plot_memory_actions_renders_without_raising(trained_dependencies):
    ax = plot_memory(trained_dependencies, is_actions=True)
    buf = io.BytesIO()
    ax.figure.savefig(buf, format="png")
    assert buf.tell() > 0


def test_plot_memory_axis_labels(trained_dependencies):
    ax = plot_memory(trained_dependencies, is_actions=True)
    assert ax.get_xlabel() == "Nof. occupied"
    assert ax.get_ylabel() == "Fee"


def test_plot_memory_cell_count_excludes_the_fully_occupied_column(trained_dependencies):
    """ch8-analysis.md section 2: nCols == n_spots, looping 0..n_spots-1
    -- the fully-occupied cell is deliberately excluded from the heat
    map, unlike AgentMemoryFactory's inclusive 0..n_spots fixture range."""
    ax = plot_memory(trained_dependencies, is_actions=True)
    n_spots = trained_dependencies.environment.parameters.n_spots
    n_fees = len(FeeEnum.all_fees())
    assert len(ax.texts) == n_spots * n_fees


def test_plot_memory_action_cells_contain_only_valid_action_letters(trained_dependencies):
    ax = plot_memory(trained_dependencies, is_actions=True)
    letters = {t.get_text() for t in ax.texts}
    assert letters <= {"A", "R"}


# ---------------------------------------------------------------------------
# agent_parking_memory_curve_plotter
# ---------------------------------------------------------------------------


def test_plot_accept_advantage_plots_one_line_per_fee(trained_dependencies):
    ax = plot_accept_advantage(trained_dependencies)
    assert len(ax.lines) == len(FeeEnum.all_fees())


def test_plot_accept_advantage_axis_labels(trained_dependencies):
    ax = plot_accept_advantage(trained_dependencies)
    assert ax.get_xlabel() == "Nof. occupied"
    assert ax.get_ylabel() == "Accept advantage"


def test_plot_accept_advantage_shows_a_legend():
    """Deliberate deviation from Java (which disables its legend) --
    documented in ch8-test-notes.md / this file's module docstring."""
    env_par = parking_parameters_factory.for_test()
    agent_par = agent_parking_parameters_factory.for_test()
    tp = trainer_parameters_factory.for_running()
    start_sup = start_state_supplier.of_defined(0, FeeEnum.NotCharging)
    dependencies = trainer_dep_factory.get_trainer_dependencies_parking(agent_par, env_par, tp, start_sup)
    ax = plot_accept_advantage(dependencies)
    assert ax.get_legend() is not None


def test_plot_accept_advantage_matches_memory_readout(trained_dependencies):
    """Data-correspondence check: the plotted y-values must equal
    Q(ACCEPT) - Q(REJECT) read directly from the agent's memory, for
    every occupancy/fee combination -- not a re-derived/smoothed value."""
    from src.chapters.ch8.domain.agent.state_action_parking import StateActionParking
    from src.chapters.ch8.domain.environment.action_parking import ActionParking
    from src.chapters.ch8.domain.environment.state_parking import StateParking

    ax = plot_accept_advantage(trained_dependencies)
    memory = trained_dependencies.agent.memory
    n_spots = trained_dependencies.environment.parameters.n_spots

    for line, fee in zip(ax.lines, FeeEnum.all_fees()):
        y_data = list(line.get_ydata())
        expected = []
        for n_occup in range(n_spots):
            s = StateParking.of_start(n_occup, fee)
            sa_acc = StateActionParking.of(s, ActionParking.ACCEPT)
            sa_rej = StateActionParking.of(s, ActionParking.REJECT)
            expected.append(memory.read(sa_acc) - memory.read(sa_rej))
        assert y_data == pytest.approx(expected)
