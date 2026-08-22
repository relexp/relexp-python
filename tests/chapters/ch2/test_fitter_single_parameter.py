"""Translated from TestFitterSingleParameter.java
(C:\\JavaCode\\relexp-java\\src\\test\\java\\chapters\\ch2\\TestFitterSingleParameter.java).

The Java test trains a FitterSingleParameter (default params: lr=0.1,
range=10, deltaX=1, defaultMemoryValue=0) for 1000 iterations against a
fixed target of 1.0 from input 0.0, then asserts convergence within
TOL=1e-3. This is deterministic (fixed data, fixed iteration count, no
randomness) and is the primary regression check that FitterSingleParameter
correctly delegates to MemoryFitterOutput's delta rule.
"""
import pytest

from src.chapters.ch2.factory.fitting_parameters_factory import produce_default
from src.chapters.ch2.implem.parameter_fitting.fitter_single_parameter import FitterSingleParameter
from src.core.gadget.training.train_data import TrainData

TOL = 1e-3
N_EPOCHS = 1000
DUMMY_IN = 0.0


@pytest.fixture
def fitter():
    return FitterSingleParameter.of(produce_default())


def test_when_fitted_then_correct(fitter):
    """Direct translation of TestFitterSingleParameter.whenFitted_thenCorrect."""
    data = TrainData.empty()
    data.add_list_in([DUMMY_IN], 1.0)
    for _ in range(N_EPOCHS):
        fitter.fit(data)
    assert fitter.read(DUMMY_IN) == pytest.approx(1.0, abs=TOL)


def test_convergence_speed_scales_with_learning_rate():
    """Additional test (not in Java) capturing the educational point of
    this chapter: a higher fixed learning rate converges toward the
    target faster (fewer iterations needed for the same tolerance)."""
    data = TrainData.empty()
    data.add_list_in([DUMMY_IN], 1.0)

    slow = FitterSingleParameter.of(produce_default())  # lr = 0.1
    from dataclasses import replace
    fast = FitterSingleParameter.of(replace(produce_default(), learning_rate=0.8))

    n = 5
    for _ in range(n):
        slow.fit(data)
        fast.fit(data)

    assert abs(1.0 - fast.read(DUMMY_IN)) < abs(1.0 - slow.read(DUMMY_IN))


def test_single_infinite_bucket_is_independent_of_input_value(fitter):
    """FitterSingleParameter.of() builds MemoryFitterOutput over a single
    infinite bucket (Java: BucketFinder.of(Range.openClosed(-inf, inf),
    1)), i.e. it behaves as one scalar memory cell regardless of which
    input value is used to fit or read it. A translation bug that used a
    finite/bounded bucket range here would break for inputs outside that
    range or would create separate memory cells per input value -- both
    would fail this test."""
    data = TrainData.empty()
    data.add_list_in([37.5], 1.0)  # fit using an arbitrary, non-zero input
    for _ in range(N_EPOCHS):
        fitter.fit(data)
    assert fitter.read(-999.0) == pytest.approx(1.0, abs=TOL)
    assert fitter.read(0.0) == pytest.approx(1.0, abs=TOL)
    assert fitter.read(-999.0) == pytest.approx(fitter.read(0.0))
