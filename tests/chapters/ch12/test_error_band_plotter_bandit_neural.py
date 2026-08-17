"""Plot smoke test for chapters.ch12's ``ErrorBandPlotterNeuralBandit``.

Java reference: chapters.ch12.plotting_bandit.ErrorBandPlotterNeuralBandit
(C:\\JavaCode\\relexp-java\\src\\main\\java\\chapters\\ch12\\plotting_bandit\\ErrorBandPlotterNeuralBandit.java).
No Java test exists (ch12-analysis.md section 7/8). One filtered
error-band chart per measure in {LOSS, VALUE_LEFT, VALUE_RIGHT}, x-axis =
"Episode" (really epoch index for the bandit trainer). Delegates to the
already-ported ``core.plotting_rl.error_band_moving_average`` pattern,
matching chapter 10's ``error_band_plotter_bandit.py`` idiom exactly
(see ``tests/chapters/ch10/test_error_band_plotter_bandit.py``).

Assumed module paths: ``src/chapters/ch12/plotting/measures_bandit_neural.py``
(``MeasuresBanditNeural(loss, value_left, value_right)``),
``src/chapters/ch12/plotting/measures_bandit_neural_enum.py``
(``MeasuresBanditNeuralEnum`` with ``LOSS``, ``VALUE_LEFT``, ``VALUE_RIGHT``,
each with a ``.description``),
``src/chapters/ch12/plotting/bandit_neural_recorder.py``
(``BanditNeuralRecorder.empty()``, ``.add(measures)``, ``.trajectory(measure)``,
``.is_empty()``, ``.size()``),
``src/chapters/ch12/plotting/error_band_plotter_bandit_neural.py``
(``plot_error_band_bandit_neural(recorder, measure, n_windows=10, ax=None) -> Axes``).
"""
import matplotlib

matplotlib.use("Agg")

import pytest

from src.chapters.ch12.plotting.bandit_neural_recorder import BanditNeuralRecorder
from src.chapters.ch12.plotting.error_band_plotter_bandit_neural import plot_error_band_bandit_neural
from src.chapters.ch12.plotting.measures_bandit_neural import MeasuresBanditNeural
from src.chapters.ch12.plotting.measures_bandit_neural_enum import MeasuresBanditNeuralEnum


@pytest.fixture
def recorder():
    r = BanditNeuralRecorder.empty()
    for i in range(20):
        r.add(MeasuresBanditNeural(loss=1.0 / (i + 1), value_left=0.1 * i, value_right=-0.1 * i))
    return r


def test_plot_error_band_bandit_neural_raises_on_empty_recorder():
    with pytest.raises(ValueError):
        plot_error_band_bandit_neural(BanditNeuralRecorder.empty(), MeasuresBanditNeuralEnum.LOSS)


def test_plot_error_band_bandit_neural_labels_axes(recorder):
    ax = plot_error_band_bandit_neural(recorder, MeasuresBanditNeuralEnum.LOSS, n_windows=5)
    assert ax.get_xlabel() == "Episode"
    assert ax.get_ylabel() == MeasuresBanditNeuralEnum.LOSS.description


def test_plot_error_band_bandit_neural_covers_value_left_and_value_right(recorder):
    for measure in (MeasuresBanditNeuralEnum.VALUE_LEFT, MeasuresBanditNeuralEnum.VALUE_RIGHT):
        ax = plot_error_band_bandit_neural(recorder, measure, n_windows=5)
        assert ax.get_ylabel() == measure.description
