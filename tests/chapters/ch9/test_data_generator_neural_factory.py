"""Tests for src.chapters.ch9.factory.data_generator_neural_factory.

Java reference: chapters.ch9.factory.DataGeneratorNeuralFactory
(C:\\JavaCode\\relexp-java\\src\\main\\java\\chapters\\ch9\\factory\\DataGeneratorNeuralFactory.java).

No Java test exists for this factory. It generates ``y = x`` training
data (no noise, a trivial identity target) for the neural-network demo.
Java uses ND4J ``INDArray``s; per CLAUDE.md's idiomatic-Python guidance
and ch9-analysis.md section 4/10 (hand-rolled NumPy network, no new ML
dependency), this port assumes plain Python lists (or 1D NumPy arrays)
rather than any tensor-framework type.

Assumed module path:
``src/chapters/ch9/factory/data_generator_neural_factory.py``, function
``generate_data(n_samples, lower, upper) -> tuple[list[float], list[float]]``.
"""
import pytest

from src.chapters.ch9.factory.data_generator_neural_factory import generate_data


def test_generate_data_returns_the_requested_number_of_samples():
    xs, ys = generate_data(10, 0, 10)
    assert len(xs) == 10
    assert len(ys) == 10


def test_generate_data_y_equals_x():
    xs, ys = generate_data(20, 0, 10)
    assert list(ys) == pytest.approx(list(xs))


def test_generate_data_spans_the_requested_range():
    xs, _ys = generate_data(50, 0, 10)
    assert xs[0] == pytest.approx(0.0)
    assert xs[-1] == pytest.approx(10.0)
