"""Tests for src.core.nextlevelrl.radial_basis.{kernel,kernels}.

Java reference: core.nextlevelrl.radial_basis.Kernel / Kernels
(C:\\JavaCode\\relexp-java\\src\\main\\java\\core\\nextlevelrl\\radial_basis\\Kernel.java,
Kernels.java), translated from
C:\\JavaCode\\relexp-java\\src\\test\\java\\chapters\\ch9\\TestKernels.java.

NOTE ON TEST LOCATION: this file mirrors the Java test's own location --
even though ``Kernel``/``Kernels`` are CORE classes (reused by chapters
11/14 per ch9-analysis.md), their only Java test lives under
``src/test/java/chapters/ch9`` (TestKernels.java), not under a
``src/test/java/core`` package. This port follows suit and places the
test under ``tests/chapters/ch9`` per ch9-analysis.md section 9's
suggested file list, while the production code itself belongs in
``src/core/nextlevelrl/radial_basis/`` (CLAUDE.md: shared core code
lives in ``src/core``, not duplicated per-chapter).

gamma/sigma relationship and activation formula (ch9-analysis.md section 6):

    gamma         = 1 / (2 * sigma^2)
    activation(x) = exp( -sum_d( gamma_d * (x_d - center_d)^2 ) )

Assumed module paths:
``src/core/nextlevelrl/radial_basis/kernel.py`` (class ``Kernel``)
``src/core/nextlevelrl/radial_basis/kernels.py`` (class ``Kernels``)
"""
import pytest

from src.core.nextlevelrl.radial_basis.kernel import Kernel
from src.core.nextlevelrl.radial_basis.kernels import Kernels


def test_empty_has_zero_kernels():
    kernels = Kernels.empty()
    assert kernels.size() == 0


def test_add_kernel_increases_size_and_is_retrievable():
    kernels = Kernels.empty()
    kernel = Kernel.of_sigmas([1.0], [1.0])
    kernels.add_kernel(kernel)
    assert kernels.size() == 1
    assert kernels.get(0) is kernel


def test_add_kernels_with_centers_and_sigmas_adds_the_right_count():
    kernels = Kernels.empty()
    centers = [1.0, 2.0]
    sigmas = [1.0, 2.0]
    kernels.add_kernels_with_centers_and_sigmas(centers, sigmas)
    assert kernels.size() == 2


def test_get_returns_kernels_in_insertion_order():
    kernels = Kernels.empty()
    kernel1 = Kernel.of_sigmas([1.0], [1.0])
    kernel2 = Kernel.of_sigmas([2.0], [2.0])
    kernels.add_kernel(kernel1)
    kernels.add_kernel(kernel2)
    assert kernels.get(0) is kernel1
    assert kernels.get(1) is kernel2


def test_get_activation_of_single_input_no_normalize_favors_the_closer_kernel():
    kernels = Kernels.empty()
    kernel1 = Kernel.of_sigmas([1.0], [1.0])
    kernel2 = Kernel.of_sigmas([2.0], [2.0])
    kernels.add_kernel(kernel1)
    kernels.add_kernel(kernel2)
    input_ = [1.0]
    activations = kernels.get_activation_of_single_input_no_normalize(input_)
    assert activations[0] > activations[1]  # input closer to kernel1's center
    assert activations[0] == pytest.approx(kernel1.activation([1.0]))


def test_kernel_activation_formula():
    """gamma = 1 / (2*sigma^2); activation(x) = exp(-gamma*(x-center)^2).
    Directly checks the formula (ch9-analysis.md section 6), independent
    of the Kernels collection."""
    import math

    sigma = 2.0
    kernel = Kernel.of_sigmas([0.0], [sigma])
    x = 3.0
    gamma = 1 / (2 * sigma * sigma)
    expected = math.exp(-gamma * x * x)
    assert kernel.activation([x]) == pytest.approx(expected, rel=1e-9)


def test_kernel_activation_at_center_is_one():
    kernel = Kernel.of_sigmas([2.5], [1.0])
    assert kernel.activation([2.5]) == pytest.approx(1.0, abs=1e-9)


def test_get_activation_of_single_input_normalizes_to_sum_one():
    kernels = Kernels.empty()
    kernels.add_kernels_with_centers_and_sigmas([0.0, 1.0, 2.0], [1.0, 1.0, 1.0])
    activations = kernels.get_activation_of_single_input([1.0])
    assert sum(activations) == pytest.approx(1.0, rel=1e-6)


def test_get_activation_of_single_input_far_from_every_kernel_uses_eps_guard():
    """ch9-analysis.md section 6: when sum(activations) < EPS (1e-6), the
    normalization denominator is (sum + EPS), not just sum -- avoids
    exact division-by-zero far from every kernel center. This test picks
    an input far enough that raw activations underflow below EPS and
    checks the two-branch behavior directly, not just "no exception"."""
    kernels = Kernels.empty()
    kernels.add_kernels_with_centers_and_sigmas([0.0], [0.1])
    far_input = [1000.0]
    raw = kernels.get_activation_of_single_input_no_normalize(far_input)
    assert sum(raw) < 1e-6  # precondition: this input triggers the EPS branch
    normalized = kernels.get_activation_of_single_input(far_input)
    expected = raw[0] / (sum(raw) + 1e-6)
    assert normalized[0] == pytest.approx(expected, rel=1e-6)
