"""Tests for the new ``core.plotting_rl.progress_plotting.RecorderProgressMeasures``.

Java reference: core.plotting_rl.progress_plotting.RecorderProgressMeasures,
ProgressMeasureEnum
(C:\\JavaCode\\relexp-java\\src\\main\\java\\core\\plotting_rl\\progress_plotting\\RecorderProgressMeasures.java,
 .../ProgressMeasureEnum.java)

``RecorderProgressMeasures`` wraps ``List<ProgressMeasures> measuresList``:
``empty()``, ``add(pm)``, ``clear()``, ``isEmpty()``,
``trajectory(measure) -> List<Double>`` (looks up a per-measure extractor
function -- e.g. ``ProgressMeasureEnum.RETURN`` -> ``pm.sumRewards()``,
``ProgressMeasureEnum.TD_ERROR`` -> ``pm.tdError()`` -- from a fixed
dict, raising for an unknown measure).

This is the object ``TrainerOneStepTdQLearning``/``TrainerOneStepTdSarsa``
append one ``ProgressMeasures`` to per episode
(``recorder.add(d.getProgressMeasures())``) and both non-animated ch4
runners plot from via ``GridPlotShowAndSave``
(``RETURN``/``TD_ERROR`` trajectories, ch4-analysis.md section 8). No
direct Java test exists; added per this agent's spec ("parameter
handling... episode reset").

``ProgressMeasureEnum`` members carry a human-readable ``description``
used as the plotted measure's axis/legend label (Java's ``toString()``
override returns the description, not the member name) -- pinned here
since ``RecorderProgressMeasures.trajectory`` is keyed by this enum.
"""
import pytest

from src.core.plotting_rl.progress_plotting.progress_measure_enum import ProgressMeasureEnum
from src.core.plotting_rl.progress_plotting.progress_measures import ProgressMeasures
from src.core.plotting_rl.progress_plotting.recorder_progress_measures import (
    RecorderProgressMeasures,
)


def test_empty_recorder_has_no_measures():
    recorder = RecorderProgressMeasures.empty()
    assert recorder.is_empty() is True
    assert recorder.measures_list == []


def test_add_appends_a_progress_measures_entry():
    recorder = RecorderProgressMeasures.empty()
    recorder.add(ProgressMeasures(sum_rewards=1.0, n_steps=1))
    assert len(recorder.measures_list) == 1
    assert recorder.is_empty() is False


def test_clear_empties_the_recorder():
    recorder = RecorderProgressMeasures.empty()
    recorder.add(ProgressMeasures(sum_rewards=1.0, n_steps=1))
    recorder.add(ProgressMeasures(sum_rewards=2.0, n_steps=2))
    recorder.clear()
    assert recorder.is_empty() is True
    assert recorder.measures_list == []


def test_trajectory_return_extracts_sum_rewards_per_episode():
    recorder = RecorderProgressMeasures.empty()
    recorder.add(ProgressMeasures(sum_rewards=-5.0, n_steps=3, td_error=0.1))
    recorder.add(ProgressMeasures(sum_rewards=-2.0, n_steps=4, td_error=0.2))
    assert recorder.trajectory(ProgressMeasureEnum.RETURN) == pytest.approx([-5.0, -2.0])


def test_trajectory_td_error_extracts_td_error_per_episode():
    recorder = RecorderProgressMeasures.empty()
    recorder.add(ProgressMeasures(sum_rewards=-5.0, n_steps=3, td_error=0.1))
    recorder.add(ProgressMeasures(sum_rewards=-2.0, n_steps=4, td_error=0.2))
    assert recorder.trajectory(ProgressMeasureEnum.TD_ERROR) == pytest.approx([0.1, 0.2])


def test_trajectory_n_steps_extracts_n_steps_per_episode_as_floats():
    recorder = RecorderProgressMeasures.empty()
    recorder.add(ProgressMeasures(sum_rewards=0.0, n_steps=7))
    assert recorder.trajectory(ProgressMeasureEnum.N_STEPS) == pytest.approx([7.0])


def test_progress_measure_enum_descriptions_are_used_as_the_display_string():
    """Java's toString() override returns the description, e.g. str(RETURN) == 'Return'."""
    assert str(ProgressMeasureEnum.RETURN) == "Return"
    assert str(ProgressMeasureEnum.TD_ERROR) == "TD error"
    assert ProgressMeasureEnum.RETURN.description == "Return"
