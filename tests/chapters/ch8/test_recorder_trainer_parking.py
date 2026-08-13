"""Tests for the new ``chapters.ch8.plotting.RecorderTrainerParking`` /
``MeasuresParkingTraining`` / ``MeasuresParkingTrainingEnum``.

Java references:
* chapters.ch8.plotting.RecorderTrainerParking
* chapters.ch8.plotting.MeasuresParkingTraining
* chapters.ch8.plotting.MeasuresParkingTrainingEnum
(C:\\JavaCode\\relexp-java\\src\\main\\java\\chapters\\ch8\\plotting\\).

No dedicated Java test file exists. Added directly per this agent's spec
("memory behavior" / recorder bookkeeping).

DEVIATION from a literal translation (documented in ch8-test-notes.md,
per ch8-analysis.md section 10's own recommendation): Java's
``MeasuresParkingTrainingEnum.EPISODE`` maps to the STEP index (not an
episode -- this task has no episodes) and is never actually plotted
(``ErrorBandPlotterParking.X_LABEL`` hardcodes ``"Step"`` instead of
using this member's description). This Python port renames the member to
``STEP`` with description ``"Step"`` -- a naming correction, not a
behavior change (it still maps ``pm.step``).
"""
import pytest

from src.chapters.ch8.plotting.measures_parking_training import MeasuresParkingTraining
from src.chapters.ch8.plotting.measures_parking_training_enum import MeasuresParkingTrainingEnum
from src.chapters.ch8.plotting.recorder_trainer_parking import RecorderTrainerParking


def _measure(step, sum_rewards, reward_average, n_occup_avg):
    return MeasuresParkingTraining(
        step=step, sum_rewards=sum_rewards, reward_average=reward_average, n_occup_avg=n_occup_avg)


def test_empty_recorder_is_empty():
    recorder = RecorderTrainerParking.empty()
    assert recorder.is_empty()


def test_add_appends_and_recorder_is_no_longer_empty():
    recorder = RecorderTrainerParking.empty()
    recorder.add(_measure(1, 1.0, 0.1, 2.0))
    assert not recorder.is_empty()
    assert len(recorder.measures_list) == 1


def test_trajectory_maps_each_measure_through_its_own_field():
    recorder = RecorderTrainerParking.empty()
    recorder.add(_measure(step=0, sum_rewards=1.0, reward_average=0.1, n_occup_avg=2.0))
    recorder.add(_measure(step=1, sum_rewards=3.0, reward_average=0.2, n_occup_avg=2.5))

    assert recorder.trajectory(MeasuresParkingTrainingEnum.STEP) == pytest.approx([0.0, 1.0])
    assert recorder.trajectory(MeasuresParkingTrainingEnum.RETURN) == pytest.approx([1.0, 3.0])
    assert recorder.trajectory(MeasuresParkingTrainingEnum.REWARD_AVG) == pytest.approx([0.1, 0.2])
    assert recorder.trajectory(MeasuresParkingTrainingEnum.NOCCUP_AVG) == pytest.approx([2.0, 2.5])


def test_measure_enum_descriptions():
    assert MeasuresParkingTrainingEnum.RETURN.description == "Return"
    assert MeasuresParkingTrainingEnum.REWARD_AVG.description == "Average reward"
    assert MeasuresParkingTrainingEnum.NOCCUP_AVG.description == "Average n. occup"
