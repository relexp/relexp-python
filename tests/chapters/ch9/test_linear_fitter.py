"""Tests for src.chapters.ch9.gradient_descent.linear_fitter.LinearFitter.

Java reference: chapters.ch9.gradient_descent.LinearFitter
(C:\\JavaCode\\relexp-java\\src\\main\\java\\chapters\\ch9\\gradient_descent\\LinearFitter.java),
translated from
C:\\JavaCode\\relexp-java\\src\\test\\java\\chapters\\ch9\\TestLinearFitter.java.

Same 5-point data set as test_weight_updater_linear.py
(``y = 5 + 10*x`` plus noise), learning_rate=0.9, n_epochs=100, tol=0.1.
Covers both single-sample stochastic batching (``fit(100, 1)``) and
full-batch (``fit(100, n_samples)``), plus ``calc_out``/``calc_outputs``
after fitting, plus ``fit_and_return_error_per_epoch``'s documented
"reference captured once, evaluated BEFORE each epoch's update" ordering
(ch9-analysis.md sections 6/10 -- easy to accidentally shift by one
epoch or use the wrong denominator when translating).

Assumed module path:
``src/chapters/ch9/gradient_descent/linear_fitter.py``, class
``LinearFitter``.
"""
import pytest

from src.chapters.ch9.gradient_descent.linear_fitter import LinearFitter
from src.chapters.ch9.gradient_descent.phi_extractor import PhiExtractor
from src.core.gadget.training.train_data import TrainData

LEARNING_RATE = 0.9
N_EPOCHS = 100
TOL = 0.1


def _phi_extractor() -> PhiExtractor:
    extractor = PhiExtractor.empty()
    extractor.add_function(lambda x: 1)
    extractor.add_function(lambda x: x[0])
    return extractor


def _five_point_data() -> TrainData:
    data = TrainData.empty()
    data.add_list_in([0.1], 5.0 + 1.0)
    data.add_list_in([0.3], 5.0 + 3.0)
    data.add_list_in([0.5], 5.0 + 5.0)
    data.add_list_in([0.8], 5.0 + 8.0)
    data.add_list_in([1.0], 5.0 + 10.0)
    return data


def _fitter() -> LinearFitter:
    return LinearFitter.of(_five_point_data(), _phi_extractor(), LEARNING_RATE)


def test_fit_from_single_sample_batches_converges_to_correct_weights():
    fitter = _fitter()
    fitter.fit(N_EPOCHS, 1)
    weights = fitter.weights
    assert weights.get(0) == pytest.approx(5.0, abs=TOL)
    assert weights.get(1) == pytest.approx(10.0, abs=TOL)


def test_fit_from_all_samples_converges_to_correct_weights():
    fitter = _fitter()
    fitter.fit(N_EPOCHS, fitter.data.n_samples())
    weights = fitter.weights
    assert weights.get(0) == pytest.approx(5.0, abs=TOL)
    assert weights.get(1) == pytest.approx(10.0, abs=TOL)


def test_fit_from_all_samples_then_correct_output():
    fitter = _fitter()
    fitter.fit(N_EPOCHS, fitter.data.n_samples())
    assert fitter.calc_out([0.1]) == pytest.approx(5.0 + 1.0, abs=TOL)
    assert fitter.calc_out([0.8]) == pytest.approx(5.0 + 8.0, abs=TOL)


def test_fit_from_all_samples_then_correct_outputs():
    fitter = _fitter()
    fitter.fit(N_EPOCHS, fitter.data.n_samples())
    outputs = fitter.calc_outputs([[0.1], [0.8]])
    assert outputs[0] == pytest.approx(5.0 + 1.0, abs=TOL)
    assert outputs[1] == pytest.approx(5.0 + 8.0, abs=TOL)


def test_fit_and_return_error_per_epoch_has_exactly_n_epochs_entries():
    fitter = _fitter()
    errors = fitter.fit_and_return_error_per_epoch(N_EPOCHS, fitter.data.n_samples())
    assert len(errors) == N_EPOCHS


def test_fit_and_return_error_per_epoch_first_entry_is_the_untrained_error():
    """The first recorded error must be the mean absolute error of the
    still-all-zero initial weights against the fixed data-set outputs,
    computed BEFORE the first epoch's update -- deterministic regardless
    of batch_size, since all-zero-weight predictions are 0 for every
    sample. Data outputs are [6, 8, 10, 13, 15] (see the 5-point fixture
    below), so the expected mean absolute error is their average."""
    fitter = _fitter()
    errors = fitter.fit_and_return_error_per_epoch(N_EPOCHS, 1)
    expected_first = sum([6.0, 8.0, 10.0, 13.0, 15.0]) / 5
    assert errors[0] == pytest.approx(expected_first, abs=TOL)


def test_fit_and_return_error_per_epoch_error_decreases_as_fit_converges():
    fitter = _fitter()
    errors = fitter.fit_and_return_error_per_epoch(N_EPOCHS, fitter.data.n_samples())
    assert errors[-1] < errors[0]
    assert errors[-1] < 1.0


def test_fit_rejects_batch_size_larger_than_n_samples():
    fitter = _fitter()
    with pytest.raises(ValueError):
        fitter.fit(N_EPOCHS, fitter.data.n_samples() + 1)


def test_fit_rejects_non_positive_n_epochs():
    fitter = _fitter()
    with pytest.raises(ValueError):
        fitter.fit(0, 1)
