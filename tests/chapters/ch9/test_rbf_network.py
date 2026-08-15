"""Tests for src.core.nextlevelrl.radial_basis.rbf_network.RbfNetwork.

Java reference: core.nextlevelrl.radial_basis.RbfNetwork
(C:\\JavaCode\\relexp-java\\src\\main\\java\\core\\nextlevelrl\\radial_basis\\RbfNetwork.java),
translated from
C:\\JavaCode\\relexp-java\\src\\test\\java\\chapters\\ch9\\TestRbfNetwork.java
-- per ch9-analysis.md section 7, this is "the chapter's only regression
test proving RbfNetwork.fit actually converges", worth porting with the
exact same tolerance/iteration count.

Same test-location note as test_kernels.py/test_activations.py: kept
under ``tests/chapters/ch9`` even though the production code is CORE.

NOTE: unlike most other modules referenced by this agent's tests,
``src/core/nextlevelrl/radial_basis/rbf_network.py`` (and its sibling
``kernel.py``/``kernels.py``/``activations.py``/``weight_updater.py``/
``td_error_clipper.py``, plus ``src/core/gadget/training/weights.py``
and the ``create_batch``/``inputs_as_list_list`` extension to
``train_data.py``) was found ALREADY IMPLEMENTED in the repository while
writing these tests (core-converter appears to have run concurrently/
already). The tests below were written against that real implementation
rather than against a guessed API -- in particular the forward-pass
method is named ``out_put`` (Python snake_case of Java's ``outPut``),
not ``output``. This is flagged in ch9-test-notes.md.

Two-kernel, two-point regression (x=0.0 -> y=1.0, x=1.0 -> y=2.0, one
kernel centered at each point, sigma=1.0, learning_rate=0.5) converges
after nFits=1000 full-batch fits to within 0.01 of both target outputs.

JAVA QUIRK PRESERVED DELIBERATELY: the Java test passes ``n_dim=2`` to
``RbfNetwork.of(kernels, learning_rate, n_dim)`` even though the actual
kernel centers/inputs are 1-dimensional (single-value arrays). This is
harmless in Java (and therefore in this port) because the ``n_dim``
argument only sizes an initial internal pre-allocation that gets
overwritten by the real per-kernel activation shape on the first fit
call -- see test_activations.py's module docstring for the same quirk
in the underlying ``Activations`` class. Preserved here exactly as
written in Java rather than "corrected" to n_dim=1.

RbfNetwork.fit(data, n_fits) does NOT sub-batch internally -- every
inner fit step uses the entire supplied TrainData (unlike
LinearFitter.fit, which does sub-batch via create_batch). This is the
behavior under test implicitly: the tiny 2-point data set is used in
full on every one of the 1000 fits.
"""
import pytest

from src.core.gadget.training.train_data import TrainData
from src.core.nextlevelrl.radial_basis.kernel import Kernel
from src.core.nextlevelrl.radial_basis.kernels import Kernels
from src.core.nextlevelrl.radial_basis.rbf_network import RbfNetwork

LEARNING_RATE = 0.5
TOL = 0.01
N_FITS = 1000
N_DIM = 2  # deliberately mismatched vs. the 1D data, see module docstring


def _two_point_setup():
    data = TrainData.empty()
    data.add_list_in([0.0], 1.0)
    data.add_list_in([1.0], 2.0)
    kernels = Kernels.empty()
    kernel1 = Kernel.of_sigmas([0.0], [1.0])
    kernel2 = Kernel.of_sigmas([1.0], [1.0])
    kernels.add_kernel(kernel1)
    kernels.add_kernel(kernel2)
    rbf_network = RbfNetwork.of(kernels, LEARNING_RATE, N_DIM)
    return rbf_network, data


def test_when_trained_then_correct_output():
    rbf_network, data = _two_point_setup()
    rbf_network.fit(data, N_FITS)
    out0 = rbf_network.out_put(data.input_as_list(0))
    out1 = rbf_network.out_put(data.input_as_list(1))
    assert out0 == pytest.approx(data.output(0), abs=TOL)
    assert out1 == pytest.approx(data.output(1), abs=TOL)


def test_n_kernels_reflects_the_supplied_kernel_collection():
    rbf_network, _data = _two_point_setup()
    assert rbf_network.n_kernels() == 2


def test_weights_start_at_zero_before_fitting():
    rbf_network, _data = _two_point_setup()
    assert rbf_network.weights.get(0) == pytest.approx(0.0)
    assert rbf_network.weights.get(1) == pytest.approx(0.0)


def test_output_before_fitting_is_zero_everywhere():
    rbf_network, _data = _two_point_setup()
    assert rbf_network.out_put([0.0]) == pytest.approx(0.0)


def test_set_weights_updates_output():
    """Data-correspondence check: out_put() must equal the weighted sum
    of NORMALIZED kernel activations (ch9-analysis.md section 6), not
    raw activations -- computed independently here from the network's
    own kernels rather than asserting a hand-picked magic number, since
    with sigma=1.0 and centers only 1.0 apart neither kernel's
    contribution is negligible at x=0."""
    rbf_network, _data = _two_point_setup()
    rbf_network.set_weights([1.0, 0.0])
    input_ = [0.0]
    a1 = rbf_network.kernels.get(0).activation(input_)
    a2 = rbf_network.kernels.get(1).activation(input_)
    expected = 1.0 * (a1 / (a1 + a2)) + 0.0 * (a2 / (a1 + a2))
    assert rbf_network.out_put(input_) == pytest.approx(expected, rel=1e-6)


def test_out_put_no_normalize_uses_raw_activations():
    """RunnerPlotSingleRbf uses out_put_no_normalize_list_in (Java:
    outPutNoNormalizeListIn) to plot each kernel's raw, un-normalized
    Gaussian bump."""
    rbf_network, _data = _two_point_setup()
    rbf_network.set_weights([1.0, 0.0])
    input_ = [0.0]
    a1 = rbf_network.kernels.get(0).activation(input_)
    assert rbf_network.out_put_no_normalize(input_) == pytest.approx(a1, rel=1e-6)
