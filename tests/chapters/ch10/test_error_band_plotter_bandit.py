"""Tests for chapters.ch10.plotting.ErrorBandPlotterBandit.

Java reference: chapters.ch10.plotting.ErrorBandPlotterBandit
(C:\\JavaCode\\relexp-java\\src\\main\\java\\chapters\\ch10\\plotting\\ErrorBandPlotterBandit.java).

No direct Java test exists (ch10-analysis.md section 7). Structurally
identical to ErrorBandPlotterCannon: ``ofFiltering`` (moving-average
filtered band, N_WINDOWS_FILTERING) vs. ``ofNoFiltering`` (raw data,
zero-width band) -- ``RunnerTrainerBandit`` uses filtering for
SUMREWARDS and no filtering for PROBLEFT/GRADLOGLEFT (ch10-analysis.md
section 3/8).

Per CLAUDE.md ("Prefer plotting functions that return figure or axes
objects so they can be tested") and the established ch8
(``plot_error_band_parking``)/ch9 pattern, this delegates to the shared
``core.plotting_rl.error_band_moving_average.plot_error_band_moving_average``
(extended with the new ``filter`` keyword -- see
tests/core/plotting_rl/test_error_band_moving_average_unfiltered.py).

Assumed module path:
``src/chapters/ch10/plotting/error_band_plotter_bandit.py``, function
``plot_error_band_bandit(recorder, measure, n_windows=10, filter=True,
ax=None) -> Axes``.
"""
import matplotlib

matplotlib.use("Agg")

import pytest

from src.chapters.ch10.bandit.domain.trainer.recorder_bandit import RecorderBandit
from src.chapters.ch10.plotting.error_band_plotter_bandit import plot_error_band_bandit
from src.chapters.ch10.plotting.measures_bandit import MeasuresBandit
from src.chapters.ch10.plotting.measures_bandit_enum import MeasuresBanditEnum


@pytest.fixture
def recorder():
    r = RecorderBandit.empty()
    for i in range(20):
        r.add(MeasuresBandit(
            sum_rewards=float(i % 2), prob_left=0.5 + i * 0.01, prob_right=0.5 - i * 0.01,
            grad_log_left=0.1 - i * 0.005, grad_log_right=-0.1 + i * 0.005))
    return r


def test_plot_error_band_bandit_raises_on_empty_recorder():
    empty_recorder = RecorderBandit.empty()
    with pytest.raises(ValueError):
        plot_error_band_bandit(empty_recorder, MeasuresBanditEnum.SUMREWARDS)


def test_plot_error_band_bandit_filtered_labels_axes(recorder):
    ax = plot_error_band_bandit(recorder, MeasuresBanditEnum.SUMREWARDS, n_windows=5, filter=True)
    assert ax.get_xlabel() == "Episode"
    assert ax.get_ylabel() == MeasuresBanditEnum.SUMREWARDS.description


def test_plot_error_band_bandit_unfiltered_plots_raw_prob_left(recorder):
    ax = plot_error_band_bandit(recorder, MeasuresBanditEnum.PROBLEFT, filter=False)
    line = ax.lines[0]
    expected = recorder.trajectory(MeasuresBanditEnum.PROBLEFT)
    assert list(line.get_ydata()) == pytest.approx(expected)


def test_plot_error_band_bandit_filtered_smooths_the_data(recorder):
    ax = plot_error_band_bandit(recorder, MeasuresBanditEnum.SUMREWARDS, n_windows=2, filter=True)
    line = ax.lines[0]
    raw = recorder.trajectory(MeasuresBanditEnum.SUMREWARDS)
    assert list(line.get_ydata()) != pytest.approx(raw)


def test_plot_error_band_bandit_gradlogleft_uses_correct_label(recorder):
    ax = plot_error_band_bandit(recorder, MeasuresBanditEnum.GRADLOGLEFT, filter=False)
    assert ax.get_ylabel() == "Grad. log left"
