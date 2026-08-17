"""Tests for chapters.ch12's ``StartStateSupplierEnum``.

Java reference: chapters.ch12.domain.inv_pendulum.environment.startstate_supplier.StartStateSupplierEnum
(C:\\JavaCode\\relexp-java\\src\\main\\java\\chapters\\ch12\\domain\\inv_pendulum\\environment\\startstate_supplier\\StartStateSupplierEnum.java),
translated from
C:\\JavaCode\\relexp-java\\src\\test\\java\\chapters\\ch12\\TestStartStateSupplierEnum.java,
TIGHTENED per ch12-analysis.md section 7's own note that the Java test's
loose upper-bound-only check "would not catch the asymmetric-scaling
bug".

*** KNOWN JAVA BUG, REPRODUCED LITERALLY -- DO NOT "FIX" ***
(ch12-analysis.md sections 1/6/10; explicit instruction from this
chapter's translation plan). The Java source:

    case RANDOM_FEASIBLE_ANGLE_ZERO_SPEED -> () -> StatePendulum.ofStart(
            RandUtil.doubleInInterval(-pp.angleMax()*K_ANGLE, pp.angleMax())*K_ANGLE, 0);

parses as ``doubleInInterval(-angleMax*K_ANGLE, angleMax) * K_ANGLE``
(K_ANGLE=0.1) -- the upper bound passed to ``doubleInInterval`` is NOT
scaled by K_ANGLE, only the lower bound and the whole result are. Effective
sampled range for the draw ``d``: ``d in [-angleMax*0.1, angleMax]``, then
``angle = d*0.1``, giving:

    angle in [-angleMax*K_ANGLE*K_ANGLE, angleMax*K_ANGLE]
           == [-angleMax*0.01, angleMax*0.1]

-- asymmetric, an order of magnitude narrower on the negative side. The
same bug shape recurs for SPEED (only) in RANDOM_FEASIBLE_ANGLE_AND_SPEED
(K_SPD=0.2):

    speed in [-angleSpeedMax*K_SPD*K_SPD, angleSpeedMax*K_SPD]
          == [-angleSpeedMax*0.04, angleSpeedMax*0.2]

RANDOM_FEASIBLE_ANGLE_AND_SPEED's ANGLE term is correctly symmetric:
``angle in [-angleMax*K_ANGLE, angleMax*K_ANGLE]``. Per this chapter's
explicit translation decision, both bugs are reproduced literally (not
"fixed to the evidently intended symmetric range") so the Python port
matches Java's actual shipped training behavior
(``HyperParametersPendulum.FAIL_PEN_START_RANDOM`` uses exactly this
supplier).

Assumed module path: ``src/chapters/ch12/domain/inv_pendulum/environment/start_state_suppliers.py``
(``StartStateSupplierEnum`` with members ``ZERO_ANGLE_ZERO_SPEED``,
``SMALL_ANGLE_ZERO_SPEED``, ``GIVEN_ANGLE_ZERO_SPEED``,
``RANDOM_SMALL_ANGLE_ZERO_SPEED``, ``RANDOM_FEASIBLE_ANGLE_ZERO_SPEED``,
``RANDOM_FEASIBLE_ANGLE_AND_SPEED``; no-arg variants exposed via
``.create()``, parameter-needing variants via ``.of(pendulum_parameters)``,
and ``GIVEN_ANGLE_ZERO_SPEED`` via ``.of_start_angle(angle)``; every
supplier object exposes ``.get_start_state() -> StatePendulum``).
"""
import pytest

from src.chapters.ch12.domain.inv_pendulum.environment.start_state_suppliers import (
    StartStateSupplierEnum,
)
from src.chapters.ch12.factory.pendulum_parameters_factory import create_for_test

TOL = 1e-6
K_ANGLE = 0.1
K_SPD = 0.2
ANGLE_CAN_RECOVER = 0.01
N_SAMPLES = 500


@pytest.fixture
def pp():
    return create_for_test()


def test_zero_angle_zero_speed():
    state = StartStateSupplierEnum.ZERO_ANGLE_ZERO_SPEED.create().get_start_state()
    assert state.angle == pytest.approx(0.0, abs=TOL)
    assert state.angular_speed == pytest.approx(0.0, abs=TOL)


def test_small_angle_zero_speed():
    state = StartStateSupplierEnum.SMALL_ANGLE_ZERO_SPEED.create().get_start_state()
    assert state.angle == pytest.approx(ANGLE_CAN_RECOVER, abs=TOL)
    assert state.angular_speed == pytest.approx(0.0, abs=TOL)


def test_given_angle_zero_speed_uses_the_passed_in_angle():
    state = StartStateSupplierEnum.GIVEN_ANGLE_ZERO_SPEED.of_start_angle(0.4).get_start_state()
    assert state.angle == pytest.approx(0.4, abs=TOL)
    assert state.angular_speed == pytest.approx(0.0, abs=TOL)


def test_random_small_angle_zero_speed_is_within_the_small_symmetric_band():
    supplier = StartStateSupplierEnum.RANDOM_SMALL_ANGLE_ZERO_SPEED.create()
    for _ in range(N_SAMPLES):
        state = supplier.get_start_state()
        assert state.angular_speed == pytest.approx(0.0, abs=TOL)
        assert -ANGLE_CAN_RECOVER <= state.angle <= ANGLE_CAN_RECOVER


# ---------------------------------------------------------------------------
# RANDOM_FEASIBLE_ANGLE_ZERO_SPEED -- literal asymmetric-scaling bug
# ---------------------------------------------------------------------------


def test_random_feasible_angle_zero_speed_speed_is_always_zero(pp):
    supplier = StartStateSupplierEnum.RANDOM_FEASIBLE_ANGLE_ZERO_SPEED.of(pp)
    for _ in range(N_SAMPLES):
        assert supplier.get_start_state().angular_speed == pytest.approx(0.0, abs=TOL)


def test_random_feasible_angle_zero_speed_angle_matches_the_literal_buggy_asymmetric_range(pp):
    """KNOWN JAVA BUG, reproduced literally (see module docstring): the
    sampled angle range is [-angleMax*K_ANGLE*K_ANGLE, angleMax*K_ANGLE],
    NOT the evidently-intended symmetric [-angleMax*K_ANGLE, angleMax*K_ANGLE]."""
    lower = -pp.angle_max * K_ANGLE * K_ANGLE
    upper = pp.angle_max * K_ANGLE
    supplier = StartStateSupplierEnum.RANDOM_FEASIBLE_ANGLE_ZERO_SPEED.of(pp)

    angles = [supplier.get_start_state().angle for _ in range(N_SAMPLES)]
    assert all(lower - TOL <= a <= upper + TOL for a in angles)
    # The negative side of the (buggy) range is 10x narrower than the
    # positive side -- confirm the distribution is genuinely asymmetric,
    # not merely bounded loosely by the (also-true but too-weak) check
    # `abs(angle) < angleMax` that the original Java test used.
    assert min(angles) >= lower - TOL
    assert max(angles) > pp.angle_max * K_ANGLE * K_ANGLE  # exceeds the "intended" symmetric bound at least once
    assert abs(lower) < abs(upper)  # sanity check on the asymmetric bound shape itself


# ---------------------------------------------------------------------------
# RANDOM_FEASIBLE_ANGLE_AND_SPEED -- angle correct, speed has the same bug
# ---------------------------------------------------------------------------


def test_random_feasible_angle_and_speed_angle_is_correctly_symmetric(pp):
    lower = -pp.angle_max * K_ANGLE
    upper = pp.angle_max * K_ANGLE
    supplier = StartStateSupplierEnum.RANDOM_FEASIBLE_ANGLE_AND_SPEED.of(pp)

    angles = [supplier.get_start_state().angle for _ in range(N_SAMPLES)]
    assert all(lower - TOL <= a <= upper + TOL for a in angles)


def test_random_feasible_angle_and_speed_speed_matches_the_literal_buggy_asymmetric_range(pp):
    """KNOWN JAVA BUG, reproduced literally (see module docstring): same
    bug shape as the angle-only supplier above, applied to the speed
    dimension with K_SPD=0.2 instead of K_ANGLE=0.1."""
    lower = -pp.angle_speed_max * K_SPD * K_SPD
    upper = pp.angle_speed_max * K_SPD
    supplier = StartStateSupplierEnum.RANDOM_FEASIBLE_ANGLE_AND_SPEED.of(pp)

    speeds = [supplier.get_start_state().angular_speed for _ in range(N_SAMPLES)]
    assert all(lower - TOL <= s <= upper + TOL for s in speeds)
    assert abs(lower) < abs(upper)
