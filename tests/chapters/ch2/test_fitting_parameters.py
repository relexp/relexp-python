"""Tests for FittingParameters and FittingParametersFactory.

Java references:
* chapters.ch2.domain.fitting.FittingParameters
* chapters.ch2.factory.FittingParametersFactory
(C:\\JavaCode\\relexp-java\\src\\main\\java\\chapters\\ch2\\domain\\fitting\\FittingParameters.java,
 .../factory/FittingParametersFactory.java)

FittingParameters is expected to be implemented as a Python dataclass
(ideally frozen, mirroring the Java record's immutability) with fields
named: learning_rate, nof_iterations, default_memory_value, range,
delta_x, margin. Being a plain dataclass means callers (e.g.
TrainingResultsGenerator, whose Java version uses Lombok's @With) can use
``dataclasses.replace(params, learning_rate=lr)`` instead of requiring
bespoke ``with_learning_rate``-style methods -- see
tests/chapters/ch2/test_training_results_generator.py, which relies on
this via ``dataclasses.replace``.

``get_x_list(n_points)`` mirrors
``ListCreatorUtil.createFromStartToEndWithNofItems(-range, range+margin,
nPoints)``, which is equivalent to ``numpy.linspace(-range, range+margin,
nPoints)`` (inclusive start/end, nItems==0 -> [], nItems==1 -> [start]).
"""
import dataclasses

import numpy as np
import pytest

from src.chapters.ch2.domain.fitting.fitting_parameters import FittingParameters
from src.chapters.ch2.factory.fitting_parameters_factory import produce_default


def _params(**overrides):
    defaults = dict(
        learning_rate=0.1,
        nof_iterations=100,
        default_memory_value=0.0,
        range=10.0,
        delta_x=1.0,
        margin=0.2,
    )
    defaults.update(overrides)
    return FittingParameters(**defaults)


def test_produce_default_matches_java_defaults():
    params = produce_default()
    assert params.learning_rate == pytest.approx(0.1)
    assert params.nof_iterations == 100
    assert params.default_memory_value == pytest.approx(0.0)
    assert params.range == pytest.approx(10.0)
    assert params.delta_x == pytest.approx(1.0)
    assert params.margin == pytest.approx(0.2)


def test_get_x_list_matches_linspace_semantics():
    params = _params(range=10.0, margin=0.2)
    x_list = params.get_x_list(5)
    expected = list(np.linspace(-10.0, 10.2, 5))
    assert x_list == pytest.approx(expected)


def test_get_x_list_zero_points_returns_empty_list():
    params = _params()
    assert params.get_x_list(0) == []


def test_get_x_list_one_point_returns_only_start():
    params = _params(range=10.0, margin=0.2)
    assert params.get_x_list(1) == pytest.approx([-10.0])


def test_is_immutable_like_the_java_record():
    """The Java type is a record (immutable); the Python translation
    should be a frozen dataclass so accidental in-place mutation (a
    common translation bug when records become plain classes) is caught
    at the type level."""
    params = _params()
    with pytest.raises(dataclasses.FrozenInstanceError):
        params.learning_rate = 0.9


def test_dataclasses_replace_creates_independent_copy():
    """Exercises the pattern TrainingResultsGenerator needs (Java's
    ``par0.withLearningRate(lr)``) without requiring a dedicated
    with_learning_rate method."""
    params = _params(learning_rate=0.1)
    updated = dataclasses.replace(params, learning_rate=0.5)
    assert updated.learning_rate == pytest.approx(0.5)
    assert params.learning_rate == pytest.approx(0.1)
