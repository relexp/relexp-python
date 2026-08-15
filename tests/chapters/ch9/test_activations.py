"""Tests for src.core.nextlevelrl.radial_basis.activations.Activations.

Java reference: core.nextlevelrl.radial_basis.Activations
(C:\\JavaCode\\relexp-java\\src\\main\\java\\core\\nextlevelrl\\radial_basis\\Activations.java),
translated from
C:\\JavaCode\\relexp-java\\src\\test\\java\\chapters\\ch9\\TestActivations.java.

Same test-location note as test_kernels.py: ``Activations`` is a CORE
class (reused by ch11/14) but its only Java test lives under
``chapters/ch9``, so this port keeps the test alongside the rest of the
translated chapter-9 test suite per ch9-analysis.md section 9.

NOTE: this module was found ALREADY IMPLEMENTED in the repository while
writing these tests (core-converter appears to have run concurrently/
already -- see test_rbf_network.py's module docstring for the same
note). The tests below are written against that real implementation:
the whole-row accessor is named ``get_sample(idx_sample)`` (Java's
overloaded ``get(int)`` split into a differently-named Python method to
avoid overload-by-arity, which Python doesn't support), while
``get(idx_sample, idx_kernel)`` returns a single scalar (Java's
``get(int, int)``). ``calculate_activations`` requires a
``TrainDataErr``-shaped object (it calls ``data.inputs()`` as a method,
not a plain ``.inputs`` attribute) -- NOT a raw ``TrainData`` -- so the
tests below wrap sample data with ``TrainDataErr.of(...)`` accordingly.

JAVA QUIRK PRESERVED DELIBERATELY (flag for reviewers): Java's
``Activations`` constructor parameter is literally named ``nDim`` and is
used only to pre-allocate each example's activation array to length
``nDim`` at construction time; it is NOT the RBF input-space
dimensionality in any semantic sense once ``calculateActivations`` runs
-- that call immediately overwrites every per-example array with the
real per-KERNEL activation vector (length == n_kernels), regardless of
whatever ``nDim`` was originally passed. TestActivations.java's own
``N_DIM = 2`` constant is used purely as an arbitrary pre-allocation
size in the ``testSize``/``testOf``/``testEmpty`` tests, and happens to
coincidentally also equal the 2-sample data set's sample count in
``testChangeActivations`` -- that coincidence is preserved faithfully
below rather than "fixed", exactly mirroring what the Java test asserts.
"""
import pytest

from src.core.gadget.training.train_data_err import TrainDataErr
from src.core.nextlevelrl.radial_basis.activations import Activations
from src.core.nextlevelrl.radial_basis.kernel import Kernel
from src.core.nextlevelrl.radial_basis.kernels import Kernels

N_DIM = 2


def test_of_reports_the_requested_number_of_samples():
    activations = Activations.of(5, N_DIM)
    assert activations.n_samples() == 5


def test_of_preallocates_every_example_to_the_requested_length():
    n_examples = 5
    activations = Activations.of(n_examples, N_DIM)
    assert activations.n_samples() == n_examples
    for i in range(n_examples):
        assert len(activations.get_sample(i)) == N_DIM


def test_empty_has_zero_samples():
    activations = Activations.empty(N_DIM)
    assert activations.n_samples() == 0


def test_calculate_activations_populates_activations_for_every_sample():
    """Mirrors TestActivations.java's testChangeActivations: a 2-sample
    TrainDataErr with one kernel, after calculate_activations, must have
    non-None/non-empty activation entries for every sample."""
    data = TrainDataErr.of([[1.0], [3.0]], [1.0, 1.0])
    kernels = Kernels.empty()
    kernel = Kernel.of_sigmas([1.0], [1.0])
    kernels.add_kernel(kernel)

    activations = Activations.of(data.n_samples(), N_DIM)
    activations.calculate_activations(data, kernels)

    # N_DIM (2) happens to equal data.n_samples() (2) in this fixture --
    # preserved faithfully from the Java test, see module docstring.
    assert activations.n_samples() == N_DIM
    assert activations.get_sample(0) is not None
    assert activations.get_sample(1) is not None


def test_calculate_activations_produces_one_activation_value_per_kernel():
    """Additional check beyond the literal Java translation: after
    calculate_activations, each sample's activation array length must
    equal the number of kernels (not the constructor's nDim argument --
    see the module-level quirk note)."""
    data = TrainDataErr.of([[1.0], [3.0]], [1.0, 1.0])
    kernels = Kernels.empty()
    kernels.add_kernels_with_centers_and_sigmas([0.0, 1.0, 2.0], [1.0, 1.0, 1.0])

    activations = Activations.of(data.n_samples(), N_DIM)
    activations.calculate_activations(data, kernels)

    assert activations.n_kernels() == 3
    for i in range(data.n_samples()):
        assert len(activations.get_sample(i)) == 3


def test_get_returns_a_single_kernels_activation():
    data = TrainDataErr.of([[0.0]], [1.0])
    kernels = Kernels.empty()
    kernels.add_kernels_with_centers_and_sigmas([0.0, 5.0], [1.0, 1.0])

    activations = Activations.of(data.n_samples(), N_DIM)
    activations.calculate_activations(data, kernels)

    whole_row = activations.get_sample(0)
    assert activations.get(0, 0) == pytest.approx(whole_row[0])
    assert activations.get(0, 1) == pytest.approx(whole_row[1])
