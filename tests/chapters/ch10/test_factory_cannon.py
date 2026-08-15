"""Tests for chapters.ch10.factory.{FactoryAgentParametersCannon,
FactoryEnvironmentParametersCannon, FactoryTrainerParametersCannon}.

Java references (C:\\JavaCode\\relexp-java\\src\\main\\java\\chapters\\ch10\\factory\\):
FactoryAgentParametersCannon.java, FactoryEnvironmentParametersCannon.java,
FactoryTrainerParametersCannon.java.

No Java tests exist for any factory class (ch10-analysis.md section 7).
Added per this agent's spec, mirroring test_factory_bandit.py.

NOTE on Double.MAX_VALUE / Double.MIN_VALUE (ch10-analysis.md section
10's flagged risk): Java's ``noClipping``/``clipIn0And45Degrees`` use
``Double.MAX_VALUE`` (~1.7976931348623157e308, matches Python's
``sys.float_info.max`` exactly) as an effectively-unbounded upper clip,
and ``Double.MIN_VALUE`` (~4.9e-324, the smallest positive SUBNORMAL
double -- NOT ``sys.float_info.min``, which is the smallest *normal*
double, ~2.2e-308) as an effectively-just-above-zero lower bound for
std. This translation assumes the factory uses ``5e-324`` (Python
represents this as the same smallest positive float64 subnormal) for
that lower bound, so that ``log(min_std)`` stays a large-but-finite
negative number rather than ``-inf`` -- tested explicitly below
(test_no_clipping_min_std_is_a_tiny_positive_finite_value).

Assumed module paths:
``src/chapters/ch10/factory/factory_agent_parameters_cannon.py``,
``src/chapters/ch10/factory/factory_environment_parameters_cannon.py``,
``src/chapters/ch10/factory/factory_trainer_parameters_cannon.py``.
"""
import math
import sys

import pytest

from src.chapters.ch10.factory.factory_agent_parameters_cannon import (
    ANGLE_MAX_RAD,
    GRADZ_MEAN_MAX,
    GRADZ_STD_MAX,
    INIT_ANGLE_MEAN,
    INIT_ANGLE_STD,
    animation,
    clip_in_0_and_45_degrees,
    clip_in_0_and_45_degrees_and_gradient,
    for_running,
    for_running_no_mean_clipping,
    no_clipping,
)
from src.chapters.ch10.factory.factory_environment_parameters_cannon import create_default
from src.chapters.ch10.factory.factory_trainer_parameters_cannon import (
    animation as trainer_animation,
    for_running as trainer_for_running,
    for_test as trainer_for_test,
)


def test_angle_max_rad_is_45_degrees_in_radians():
    assert ANGLE_MAX_RAD == pytest.approx(math.radians(45))


def test_init_angle_mean_and_std_are_pi_over_16():
    assert INIT_ANGLE_MEAN == pytest.approx(math.pi / 16)
    assert INIT_ANGLE_STD == pytest.approx(math.pi / 16)


def test_gradz_max_constants():
    assert GRADZ_MEAN_MAX == pytest.approx(1e-3)
    assert GRADZ_STD_MAX == pytest.approx(1e-3)


def test_no_clipping_preserves_the_given_mean_and_std():
    p = no_clipping(0.3, 0.1)
    assert p.mean_and_std_init.mean == pytest.approx(0.3)
    assert p.mean_and_std_init.std == pytest.approx(0.1)


def test_no_clipping_bounds_are_effectively_unbounded():
    p = no_clipping(0.3, 0.1)
    assert p.mean_and_std_max.mean == pytest.approx(sys.float_info.max)
    assert p.mean_and_std_max.std == pytest.approx(sys.float_info.max)
    assert p.mean_and_std_min.mean == pytest.approx(-sys.float_info.max)
    assert p.gradz_mean_max == pytest.approx(sys.float_info.max)
    assert p.gradz_std_max == pytest.approx(sys.float_info.max)


def test_no_clipping_min_std_is_a_tiny_positive_finite_value():
    """See module docstring: Java's Double.MIN_VALUE, not
    sys.float_info.min -- must be > 0 and its log must be finite."""
    p = no_clipping(0.3, 0.1)
    assert p.mean_and_std_min.std > 0.0
    assert math.isfinite(math.log(p.mean_and_std_min.std))


def test_clip_in_0_and_45_degrees_bounds_the_mean():
    p = clip_in_0_and_45_degrees(INIT_ANGLE_MEAN, INIT_ANGLE_STD)
    assert p.mean_and_std_min.mean == pytest.approx(0.0)
    assert p.mean_and_std_max.mean == pytest.approx(ANGLE_MAX_RAD)


def test_clip_in_0_and_45_degrees_leaves_gradient_unclipped():
    p = clip_in_0_and_45_degrees(INIT_ANGLE_MEAN, INIT_ANGLE_STD)
    assert p.gradz_mean_max == pytest.approx(sys.float_info.max)
    assert p.gradz_std_max == pytest.approx(sys.float_info.max)


def test_clip_in_0_and_45_degrees_and_gradient_adds_gradient_clipping():
    p = clip_in_0_and_45_degrees_and_gradient(INIT_ANGLE_MEAN, INIT_ANGLE_STD)
    assert p.mean_and_std_min.mean == pytest.approx(0.0)
    assert p.mean_and_std_max.mean == pytest.approx(ANGLE_MAX_RAD)
    assert p.gradz_mean_max == pytest.approx(1e-3)
    assert p.gradz_std_max == pytest.approx(1e-3)


def test_for_running_equals_clip_in_0_and_45_and_gradient_at_init_angles():
    p = for_running()
    assert p.mean_and_std_init.mean == pytest.approx(INIT_ANGLE_MEAN)
    assert p.mean_and_std_init.std == pytest.approx(INIT_ANGLE_STD)
    assert p.gradz_mean_max == pytest.approx(1e-3)


def test_for_running_no_mean_clipping_has_no_gradient_clip():
    p = for_running_no_mean_clipping()
    assert p.mean_and_std_init.mean == pytest.approx(INIT_ANGLE_MEAN)
    assert p.gradz_mean_max == pytest.approx(sys.float_info.max)


def test_animation_uses_half_the_initial_std():
    p = animation()
    assert p.mean_and_std_init.mean == pytest.approx(INIT_ANGLE_MEAN)
    assert p.mean_and_std_init.std == pytest.approx(INIT_ANGLE_STD / 2)
    assert p.gradz_mean_max == pytest.approx(1e-3)


def test_environment_parameters_create_default():
    p = create_default()
    assert p.wind_resistance_coefficient == pytest.approx(1e-5)
    assert p.speed_init == pytest.approx(300.0)
    assert p.constant_of_gravity == pytest.approx(9.81)
    assert p.distance_target == pytest.approx(800)


def test_trainer_parameters_for_test():
    p = trainer_for_test()
    assert p.denom_min_grad_log == pytest.approx(1e-5)
    assert p.n_episodes == 1000
    assert p.learning_rate_start == pytest.approx(0.01)
    assert p.learning_rate_end == pytest.approx(0.01)


def test_trainer_parameters_for_running():
    p = trainer_for_running()
    assert p.denom_min_grad_log == pytest.approx(1e-3)
    assert p.n_episodes == 10_000
    assert p.learning_rate_start == pytest.approx(1e-3)
    assert p.learning_rate_end == pytest.approx(1e-4)


def test_trainer_parameters_animation():
    p = trainer_animation()
    assert p.denom_min_grad_log == pytest.approx(1e-3)
    assert p.n_episodes == 1000
    assert p.learning_rate_start == pytest.approx(0.5)
    assert p.learning_rate_end == pytest.approx(0.5)
