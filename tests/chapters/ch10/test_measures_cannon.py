"""Tests for chapters.ch10.plotting.MeasuresCannon / MeasuresCannonEnum.

Java references: chapters.ch10.plotting.MeasuresCannon,
chapters.ch10.plotting.MeasuresCannonEnum
(C:\\JavaCode\\relexp-java\\src\\main\\java\\chapters\\ch10\\plotting\\MeasuresCannon.java,
MeasuresCannonEnum.java).

No direct Java test exists for either class (only exercised indirectly
through TrainerCannon/TestTrainerCannon). Added per this agent's spec
since a translation slip in ``getMeasures`` or in the degree-conversion
enum entries would silently distort every chart chapter 10's cannon
runner produces.

MeasuresCannon.getMeasures(gMinusBase, base, experience, gradLog,
meanAndStd) builds the flat measures record. MeasuresCannonEnum's
ANGLE/MEAN/STD entries convert the stored radians to degrees for
plotting (ch10-analysis.md section 2); the others read their field
directly.

Assumed module paths:
``src/chapters/ch10/plotting/measures_cannon.py`` -- dataclass
``MeasuresCannon(return_minus_base, base, angle, distance, grad_log_z_mean,
grad_log_z_std, mean, std)`` + a static ``get_measures(g_minus_base,
base, experience, grad_log, mean_and_std) -> MeasuresCannon``.
``src/chapters/ch10/plotting/measures_cannon_enum.py`` --
``MeasuresCannonEnum``.
"""
import math

import pytest

from src.chapters.ch10.cannon.domain.environment.step_return_cannon import StepReturnCannon
from src.chapters.ch10.cannon.domain.trainer.experience_cannon import ExperienceCannon
from src.chapters.ch10.plotting.measures_cannon import MeasuresCannon
from src.chapters.ch10.plotting.measures_cannon_enum import MeasuresCannonEnum
from src.core.gadget.math.mean_and_std import MeanAndStd
from src.core.nextlevelrl.gradient.gradient_mean_and_log_std import GradientMeanAndLogStd


def _sample_measures():
    action_rad = math.pi / 6  # 30 degrees
    experience = ExperienceCannon(action_rad, StepReturnCannon(reward=-5.0, distance=795.0, angle=action_rad))
    grad_log = GradientMeanAndLogStd.of(0.1, -0.2)
    mean_and_std = MeanAndStd.of(math.pi / 5, 0.05)  # 36 degrees mean
    return MeasuresCannon.get_measures(
        g_minus_base=-4.5, base=-0.5, experience=experience,
        grad_log=grad_log, mean_and_std=mean_and_std)


def test_get_measures_populates_all_fields_from_their_sources():
    measures = _sample_measures()
    assert measures.return_minus_base == pytest.approx(-4.5)
    assert measures.base == pytest.approx(-0.5)
    assert measures.angle == pytest.approx(math.pi / 6)
    assert measures.distance == pytest.approx(795.0)
    assert measures.grad_log_z_mean == pytest.approx(0.1)
    assert measures.grad_log_z_std == pytest.approx(-0.2)
    assert measures.mean == pytest.approx(math.pi / 5)
    assert measures.std == pytest.approx(0.05)


def test_return_minus_base_and_base_enums_read_directly():
    measures = _sample_measures()
    assert MeasuresCannonEnum.RETURN_MINUS_BASE.map_function(measures) == pytest.approx(-4.5)
    assert MeasuresCannonEnum.BASE.map_function(measures) == pytest.approx(-0.5)


def test_angle_valued_measures_are_converted_to_degrees():
    """ANGLE/MEAN/STD are plotted in degrees, converted from the radians
    stored in the record (ch10-analysis.md section 2/8)."""
    measures = _sample_measures()
    assert MeasuresCannonEnum.ANGLE.map_function(measures) == pytest.approx(30.0, abs=1e-6)
    assert MeasuresCannonEnum.MEAN.map_function(measures) == pytest.approx(36.0, abs=1e-6)
    assert MeasuresCannonEnum.STD.map_function(measures) == pytest.approx(math.degrees(0.05), abs=1e-6)


def test_distance_and_grad_log_measures_are_not_converted():
    measures = _sample_measures()
    assert MeasuresCannonEnum.DISTANCE.map_function(measures) == pytest.approx(795.0)
    assert MeasuresCannonEnum.GRADLOGZMEAN.map_function(measures) == pytest.approx(0.1)
    assert MeasuresCannonEnum.GRADLOGZSTD.map_function(measures) == pytest.approx(-0.2)
