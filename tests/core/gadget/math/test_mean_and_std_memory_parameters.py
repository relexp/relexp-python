"""Tests for the new ``core.foundation.gadget.math.MeanAndStdMemoryParameters``.

Java reference: core.foundation.gadget.math.MeanAndStdMemoryParameters
(C:\\JavaCode\\relexp-java\\src\\main\\java\\core\\foundation\\gadget\\math\\MeanAndStdMemoryParameters.java)

No direct Java test exists. Per ch10-analysis.md sections 4/9, this is a
required new CORE dependency for ``MemoryCannon`` -- a ``(zMean, zStd)``
pair distinct from ``MeanAndStd``: it holds log-std *z-space* values, not
``(mean, std)`` directly, so (unlike ``MeanAndStd.of``) it must NOT
validate ``std >= 0`` -- ``zStd`` is a log and is legitimately negative
whenever ``std < 1`` (e.g. the chapter's own ``INIT_ANGLE_STD = pi/16``
gives ``zStd = log(pi/16) ~= -1.6``).

Assumed module path:
``src/core/gadget/math/mean_and_std_memory_parameters.py``, dataclass
``MeanAndStdMemoryParameters(z_mean: float, z_std: float)`` with a static
``of(z_mean, z_std)`` factory (this codebase's established convention).
"""
import pytest

from src.core.gadget.math.mean_and_std_memory_parameters import MeanAndStdMemoryParameters


def test_of_stores_z_mean_and_z_std():
    p = MeanAndStdMemoryParameters.of(0.5, -1.6)
    assert p.z_mean == pytest.approx(0.5)
    assert p.z_std == pytest.approx(-1.6)


def test_of_allows_negative_z_std():
    """z_std = log(std) is legitimately negative whenever std < 1 -- must
    NOT raise, unlike MeanAndStd's std >= 0 validation."""
    p = MeanAndStdMemoryParameters.of(0.0, -5.0)
    assert p.z_std == pytest.approx(-5.0)


def test_of_allows_positive_z_std_too():
    p = MeanAndStdMemoryParameters.of(0.0, 3.2)
    assert p.z_std == pytest.approx(3.2)
