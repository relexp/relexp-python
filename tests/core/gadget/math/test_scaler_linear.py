"""Tests for the NEW ``src.core.gadget.math.scaler_linear`` module.

Java reference: ``core.foundation.gadget.math.ScalerLinear``
(C:\\JavaCode\\relexp-java\\src\\main\\java\\core\\foundation\\gadget\\math\\ScalerLinear.java)
-- no Python port exists yet anywhere in ``src/core``
(``claude/translation/ch12-analysis.md`` section 4). Generic, reusable
math: an affine map ``out = m*in + b`` solved from two (domain, range)
correspondence points ``(d0 -> r0), (d1 -> r1)``. Used by chapter 12's
``PendulumScaler`` (see ``tests/chapters/ch12/test_pendulum_scaler.py``)
but belongs in ``core/gadget/math/`` per CLAUDE.md ("do not create
chapter-local copies of shared core functionality"), matching where the
Java class lives (``core.foundation.gadget.math``) relative to the
already-ported ``core/gadget/math/`` package.

ASSUMED INTERFACE (``src/core/gadget/math/scaler_linear.py``)::

    @dataclass
    class ScalerLinear:
        m: float
        b: float

        @staticmethod
        def of(d0: float, d1: float, r0: float, r1: float) -> "ScalerLinear":
            '''Solves m, b such that calc_out(d0) == r0 and calc_out(d1) == r1.'''

        def calc_out(self, x: float) -> float:
            '''out = m*x + b.'''

        def calc_in(self, y: float) -> float:
            '''Inverse of calc_out: in = (y - b) / m.'''
"""
import pytest

from src.core.gadget.math.scaler_linear import ScalerLinear

TOL = 1e-6


def test_identity_map_when_domain_equals_range():
    scaler = ScalerLinear.of(d0=-1.0, d1=1.0, r0=-1.0, r1=1.0)
    assert scaler.calc_out(0.5) == pytest.approx(0.5, abs=TOL)
    assert scaler.calc_out(-1.0) == pytest.approx(-1.0, abs=TOL)
    assert scaler.calc_out(1.0) == pytest.approx(1.0, abs=TOL)


def test_half_scale_map():
    """Mirrors TestPendulumScaler's angular-speed case: domain
    [-2, 2] -> range [-1, 1] halves every value."""
    scaler = ScalerLinear.of(d0=-2.0, d1=2.0, r0=-1.0, r1=1.0)
    assert scaler.calc_out(0.5) == pytest.approx(0.25, abs=TOL)
    assert scaler.calc_out(2.0) == pytest.approx(1.0, abs=TOL)
    assert scaler.calc_out(-2.0) == pytest.approx(-1.0, abs=TOL)


def test_asymmetric_domain_and_range():
    # d in [0, 10] -> r in [100, 200]: m=10, b=100
    scaler = ScalerLinear.of(d0=0.0, d1=10.0, r0=100.0, r1=200.0)
    assert scaler.calc_out(0.0) == pytest.approx(100.0, abs=TOL)
    assert scaler.calc_out(10.0) == pytest.approx(200.0, abs=TOL)
    assert scaler.calc_out(5.0) == pytest.approx(150.0, abs=TOL)


def test_calc_in_is_the_inverse_of_calc_out():
    scaler = ScalerLinear.of(d0=-3.0, d1=7.0, r0=0.0, r1=1.0)
    for x in (-3.0, -1.5, 0.0, 2.3, 7.0):
        assert scaler.calc_in(scaler.calc_out(x)) == pytest.approx(x, abs=TOL)


def test_calc_in_matches_known_asymmetric_map():
    scaler = ScalerLinear.of(d0=0.0, d1=10.0, r0=100.0, r1=200.0)
    assert scaler.calc_in(150.0) == pytest.approx(5.0, abs=TOL)
    assert scaler.calc_in(100.0) == pytest.approx(0.0, abs=TOL)
