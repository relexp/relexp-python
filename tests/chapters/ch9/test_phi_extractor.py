"""Tests for src.chapters.ch9.gradient_descent.phi_extractor.PhiExtractor.

Java reference: chapters.ch9.gradient_descent.PhiExtractor
(C:\\JavaCode\\relexp-java\\src\\main\\java\\chapters\\ch9\\gradient_descent\\PhiExtractor.java),
translated from
C:\\JavaCode\\relexp-java\\src\\test\\java\\chapters\\ch9\\TestPhiExtractor.java.

PhiExtractor holds a list of feature functions (Java:
``ToDoubleFunction<List<Double>>``; Python: any ``Callable[[list[float]],
float]``) applied to an input vector to build the feature vector phi(x).
``RunnerLinearFitter`` configures it with a bias term (``lambda x: 1``)
and the identity feature (``lambda x: x[0]``) -- a 1D-input, 2-weight
linear model ``y = w0 + w1*x``.

Assumed module path (ch9-analysis.md section 9):
``src/chapters/ch9/gradient_descent/phi_extractor.py``, class
``PhiExtractor``.
"""
import pytest

from src.chapters.ch9.gradient_descent.phi_extractor import PhiExtractor

TOL = 0.001


def test_of_creates_an_extractor_from_a_function_list():
    extractor = PhiExtractor.of([])
    assert extractor is not None


def test_n_phis_counts_the_functions():
    extractor = PhiExtractor.of([lambda x: 1.0, lambda x: 2.0])
    assert extractor.n_phis() == 2


def test_get_phi_applies_the_correct_function_at_each_index():
    extractor = PhiExtractor.of([lambda x: 1, lambda x: x[0]])
    x = 0.0
    input_ = [x]
    assert extractor.get_phi(input_, 0) == pytest.approx(1.0, abs=TOL)
    assert extractor.get_phi(input_, 1) == pytest.approx(x, abs=TOL)


def test_get_phi_with_nonzero_input():
    extractor = PhiExtractor.of([lambda x: 1, lambda x: x[0]])
    input_ = [3.5]
    assert extractor.get_phi(input_, 0) == pytest.approx(1.0, abs=TOL)
    assert extractor.get_phi(input_, 1) == pytest.approx(3.5, abs=TOL)


def test_empty_plus_add_function_builder_style():
    extractor = PhiExtractor.empty()
    extractor.add_function(lambda x: 1)
    extractor.add_function(lambda x: x[0])
    x = 0.0
    input_ = [x]
    assert extractor.get_phi(input_, 0) == pytest.approx(1.0, abs=TOL)
    assert extractor.get_phi(input_, 1) == pytest.approx(x, abs=TOL)


def test_empty_has_zero_phis():
    assert PhiExtractor.empty().n_phis() == 0


def test_two_empty_instances_do_not_share_state():
    """Guards against a mutable-default-argument translation bug, same
    pattern as TrainData.empty()."""
    first = PhiExtractor.empty()
    second = PhiExtractor.empty()
    first.add_function(lambda x: 1.0)
    assert second.n_phis() == 0


def test_get_phi_rejects_an_out_of_range_index():
    extractor = PhiExtractor.of([lambda x: 1.0])
    with pytest.raises((ValueError, IndexError)):
        extractor.get_phi([0.0], 5)
