"""Tests for src.chapters.ch9.gradient_descent.output_calculator.OutputCalculator.

Java reference: chapters.ch9.gradient_descent.OutPutCalculator
(C:\\JavaCode\\relexp-java\\src\\main\\java\\chapters\\ch9\\gradient_descent\\OutPutCalculator.java),
translated from
C:\\JavaCode\\relexp-java\\src\\test\\java\\chapters\\ch9\\TestOutPutCalculator.java.

The linear model's forward pass: ``output = sum(phi[i] * weights[i] for i
in range(n_phis))``.

Naming note (flagged in ch9-test-notes.md): the Java class is named
``OutPutCalculator`` (unusual mid-word capitalization). This port assumes
the idiomatic Python spelling ``OutputCalculator`` in module
``output_calculator.py`` (CLAUDE.md: "Prefer idiomatic Python"). If the
chapter-converter prefers a literal-spelling match for easier
side-by-side comparison with the Java source, only the class name/import
here would need to change -- the behavior under test would not.

Assumed module path: ``src/chapters/ch9/gradient_descent/output_calculator.py``.
"""
import pytest

from src.chapters.ch9.gradient_descent.output_calculator import OutputCalculator
from src.chapters.ch9.gradient_descent.phi_extractor import PhiExtractor
from src.core.gadget.training.weights import Weights

TOL = 0.001


def test_construction_from_a_phi_extractor():
    calculator = OutputCalculator.of(PhiExtractor.empty())
    assert calculator is not None


def test_output_is_the_dot_product_of_phi_and_weights():
    extractor = PhiExtractor.of([lambda x: 1.0, lambda x: 2.0])
    calculator = OutputCalculator.of(extractor)
    weights = Weights.of([1.0, 2.0])
    input_ = [1.0, 2.0]
    expected = 1.0 * 1.0 + 2.0 * 2.0
    assert calculator.output(weights, input_) == pytest.approx(expected, abs=TOL)


def test_output_is_zero_with_all_zero_weights():
    extractor = PhiExtractor.of([lambda x: 1.0, lambda x: 2.0])
    calculator = OutputCalculator.of(extractor)
    weights = Weights.of([0.0, 0.0])
    input_ = [1.0, 2.0]
    assert calculator.output(weights, input_) == pytest.approx(0.0, abs=TOL)


def test_output_with_bias_and_identity_feature_on_a_single_element_input():
    extractor = PhiExtractor.of([lambda x: 1.0, lambda x: x[0]])
    calculator = OutputCalculator.of(extractor)
    weights = Weights.of([1.0, 2.0])
    input_ = [1.0]
    expected = 1 * 1.0 + 2 * 1.0
    assert calculator.output(weights, input_) == pytest.approx(expected, abs=TOL)
