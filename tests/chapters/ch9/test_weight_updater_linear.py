"""Tests for src.chapters.ch9.gradient_descent.weight_updater_linear.WeightUpdaterLinear.

Java reference: chapters.ch9.gradient_descent.WeightUpdaterLinear
(C:\\JavaCode\\relexp-java\\src\\main\\java\\chapters\\ch9\\gradient_descent\\WeightUpdaterLinear.java),
translated from
C:\\JavaCode\\relexp-java\\src\\test\\java\\chapters\\ch9\\TestWeightUpdaterLinear.java.

Batch gradient descent, PLUS sign (ch9-analysis.md section 6):

    error[i]    = target[i] - dot(phi(input[i]), weights)
    gradient[d] = mean_i( error[i] * phi(input[i])[d] )
    weights[d] += learning_rate * gradient[d]

100 iterations of ``update_weights(full_data, weights)`` (batch = the
whole 5-point data set every call -- no ``create_batch`` sampling
involved, deterministic) starting from all-zero weights converges to
``w0~=5.0, w1~=10.0`` within tolerance 0.1 on a small hand-typed 5-point
data set representing ``y = 5 + 10*x`` plus noise.

Assumed module path:
``src/chapters/ch9/gradient_descent/weight_updater_linear.py``, class
``WeightUpdaterLinear``.
"""
import pytest

from src.chapters.ch9.gradient_descent.phi_extractor import PhiExtractor
from src.chapters.ch9.gradient_descent.weight_updater_linear import WeightUpdaterLinear
from src.core.gadget.training.train_data import TrainData
from src.core.gadget.training.weights import Weights

LEARNING_RATE = 0.9
N_OF_WEIGHTS = 2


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


def test_given_data_when_update_then_correct_weights():
    updater = WeightUpdaterLinear.of(LEARNING_RATE, _phi_extractor())
    data = _five_point_data()
    weights = Weights.all_zero(N_OF_WEIGHTS)
    for _ in range(100):
        updater.update_weights(data, weights)
    assert weights.get(0) == pytest.approx(5.0, abs=0.1)
    assert weights.get(1) == pytest.approx(10.0, abs=0.1)


def test_update_weights_moves_weights_toward_reducing_error_on_first_call():
    """A single update step should move weights in a direction that
    reduces total squared error on the training data -- catches a wrong
    sign (minus instead of plus) or a swapped error definition."""
    updater = WeightUpdaterLinear.of(LEARNING_RATE, _phi_extractor())
    data = _five_point_data()
    weights = Weights.all_zero(N_OF_WEIGHTS)

    def sse():
        from src.chapters.ch9.gradient_descent.output_calculator import OutputCalculator
        calc = OutputCalculator.of(_phi_extractor())
        return sum(
            (data.output(i) - calc.output(weights, data.input_as_list(i))) ** 2
            for i in range(data.n_samples())
        )

    error_before = sse()
    updater.update_weights(data, weights)
    error_after = sse()
    assert error_after < error_before


def test_update_weights_requires_weights_length_to_match_n_phis():
    updater = WeightUpdaterLinear.of(LEARNING_RATE, _phi_extractor())
    data = _five_point_data()
    mismatched_weights = Weights.all_zero(3)
    with pytest.raises(ValueError):
        updater.update_weights(data, mismatched_weights)
