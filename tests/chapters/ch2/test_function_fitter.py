"""Translated from TestFunctionFitter.java
(C:\\JavaCode\\relexp-java\\src\\test\\java\\chapters\\ch2\\TestFunctionFitter.java).

The Java test trains a FitterFunctionOutput (default params: range=10,
deltaX=1, margin=0.2, lr=0.1) for 1000 iterations on 3 fixed samples
(-10 -> 0.0, 0 -> 0.5, 10 -> 1.0), then asserts exactly 3 distinct
buckets were touched (``getMemory().size() == 3``) and that each of the
3 points reads back within TOL=1e-3. Deterministic (fixed data/iteration
count, no randomness).

FitterFunctionOutput is expected to expose:
* ``get_memory() -> TabularMemory``
* ``fit(data: TrainData) -> None``
* ``read(x: float) -> float``            (single value, no clipping -- can raise)
* ``read_list(xs: list[float]) -> list[float]``  (clips each x first, per FitterOutCalculator)
"""
import pytest

from src.chapters.ch2.factory.fitter_function_factory import produce_output
from src.chapters.ch2.factory.fitting_parameters_factory import produce_default
from src.core.gadget.training.train_data import TrainData

TOL = 1e-3
N_EPOCHS = 1000


@pytest.fixture
def fitter():
    return produce_output(produce_default())


def test_when_fitted_then_correct(fitter):
    """Direct translation of TestFunctionFitter.whenFitted_thenCorrect."""
    data = TrainData.empty()
    data.add_list_in([-10.0], 0.0)
    data.add_list_in([0.0], 0.5)
    data.add_list_in([10.0], 1.0)
    for _ in range(N_EPOCHS):
        fitter.fit(data)
    assert fitter.get_memory().size() == 3
    assert fitter.read(-10.0) == pytest.approx(0.0, abs=TOL)
    assert fitter.read(0.0) == pytest.approx(0.5, abs=TOL)
    assert fitter.read(10.0) == pytest.approx(1.0, abs=TOL)


def test_single_value_read_out_of_declared_range_raises(fitter):
    """FitterFunctionOutput.read(double) delegates straight to
    MemoryFitterOutput.read without clipping, so it must raise for values
    outside the closed [-range, range] bucket range -- unlike
    read_list (see test_read_list_clips_inputs_before_lookup below)."""
    data = TrainData.empty()
    data.add_list_in([0.0], 0.5)
    fitter.fit(data)
    with pytest.raises(ValueError):
        fitter.read(11.0)


def test_read_list_clips_inputs_before_lookup(fitter):
    """FitterOutCalculator.produceOutput clips x into
    [-range, range - margin] (note: the margin is only subtracted from
    the UPPER bound) before reading, so read_list never raises even for
    x far beyond the trained/valid range, and any x >= range - margin
    resolves to the same bucket as range - margin itself. Default params:
    range=10, margin=0.2 -> clip upper bound is 9.8."""
    data = TrainData.empty()
    data.add_list_in([9.9], 1.0)  # falls in the same bucket as 9.8 (deltaX=1)
    fitter.fit(data)

    clipped_edge_value = fitter.read(9.8)
    far_beyond_range_value = fitter.read_list([100.0])[0]

    assert far_beyond_range_value == pytest.approx(clipped_edge_value)


def test_read_list_preserves_order_and_length(fitter):
    """Training the upper sample at exactly ``x = range`` (10.0) would land
    it in the singleton edge bucket 20 (BucketFinder.closed(-10, 10, 1)
    treats 10.0 as its own bucket, distinct from [9, 10)'s bucket 19), but
    read_list clips every query into [-range, range - margin] = [-10, 9.8]
    before reading (see FitterOutCalculator.produceOutput /
    C:\\JavaCode\\relexp-java\\src\\main\\java\\chapters\\ch2\\impl\\function_fitting\\FitterOutCalculator.java,
    ported verbatim). That clip can never produce exactly 10.0 again, so
    bucket 20 is structurally unreachable through read_list -- in Java as
    well as Python. Training at 9.9 instead keeps the sample in bucket 19,
    the same bucket the clipped query (10.0 -> 9.8) resolves to, matching
    the pattern already used by test_read_list_clips_inputs_before_lookup."""
    data = TrainData.empty()
    data.add_list_in([-10.0], 0.0)
    data.add_list_in([0.0], 0.5)
    data.add_list_in([9.9], 1.0)
    for _ in range(N_EPOCHS):
        fitter.fit(data)

    xs = [-10.0, 0.0, 10.0]
    ys = fitter.read_list(xs)
    assert len(ys) == len(xs)
    assert ys == pytest.approx([0.0, 0.5, 1.0], abs=TOL)
