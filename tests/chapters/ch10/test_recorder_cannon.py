"""Tests for chapters.ch10.cannon.domain.trainer.RecorderCannon.

Java reference: chapters.ch10.cannon.domain.trainer.RecorderCannon
(C:\\JavaCode\\relexp-java\\src\\main\\java\\chapters\\ch10\\cannon\\domain\\trainer\\RecorderCannon.java).

No direct Java test exists (only exercised indirectly through
TrainerCannon/TestTrainerCannon). Added per this agent's spec, mirroring
RecorderBandit's coverage and the established RecorderTrainerParking
(ch8)/NeuralOneDimRegressionRecorder (ch9) pattern.

Java's ``addRecording`` also does a debug ``System.out.println`` --
dropped in the Python port as noted in ch10-analysis.md section 10 (no
return value or test dependency, safe to omit).

Assumed module path:
``src/chapters/ch10/cannon/domain/trainer/recorder_cannon.py`` -- class
``RecorderCannon`` with ``.empty()``, ``.add(measures)``, ``.is_empty()``,
``.size()``, ``.clear()``, ``.trajectory(measure_enum) -> list[float]``.
"""
import pytest

from src.chapters.ch10.cannon.domain.trainer.recorder_cannon import RecorderCannon
from src.chapters.ch10.plotting.measures_cannon import MeasuresCannon
from src.chapters.ch10.plotting.measures_cannon_enum import MeasuresCannonEnum


def _measures(return_minus_base, base=0.0):
    return MeasuresCannon(
        return_minus_base=return_minus_base, base=base, angle=0.1, distance=790.0,
        grad_log_z_mean=0.0, grad_log_z_std=0.0, mean=0.1, std=0.1,
    )


@pytest.fixture
def recorder_cannon():
    return RecorderCannon.empty()


def test_empty_recorder_cannon(recorder_cannon):
    assert recorder_cannon.is_empty()
    assert recorder_cannon.size() == 0


def test_add_and_trajectory(recorder_cannon):
    recorder_cannon.add(_measures(-1.0))
    recorder_cannon.add(_measures(-0.5))
    traj = recorder_cannon.trajectory(MeasuresCannonEnum.RETURN_MINUS_BASE)
    assert recorder_cannon.size() == 2
    assert traj == pytest.approx([-1.0, -0.5])


def test_clear_empties_the_recorder(recorder_cannon):
    recorder_cannon.add(_measures(-1.0))
    recorder_cannon.clear()
    assert recorder_cannon.is_empty()
    assert recorder_cannon.size() == 0


def test_trajectory_preserves_insertion_order(recorder_cannon):
    for i in range(5):
        recorder_cannon.add(_measures(float(i)))
    traj = recorder_cannon.trajectory(MeasuresCannonEnum.RETURN_MINUS_BASE)
    assert traj == pytest.approx([0.0, 1.0, 2.0, 3.0, 4.0])
