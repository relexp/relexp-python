"""Tests for TabularMemory.

Java reference: chapters.ch2.domain.fitting.TabularMemory
(C:\\JavaCode\\relexp-java\\src\\main\\java\\chapters\\ch2\\domain\\fitting\\TabularMemory.java)

Wraps a bucket-index -> value mapping with a default value returned for
unseen buckets (Java: ``memory.getOrDefault(index, defaultMemoryValue)``).
``size()`` is used directly by the translated TestFunctionFitter
(tests/chapters/ch2/test_function_fitter.py) to assert exactly 3 distinct
buckets get touched during training.
"""
import pytest

from src.chapters.ch2.domain.fitting.fitting_parameters import FittingParameters
from src.chapters.ch2.domain.fitting.tabular_memory import TabularMemory


def _params(default_memory_value=0.0):
    return FittingParameters(
        learning_rate=0.1,
        nof_iterations=1,
        default_memory_value=default_memory_value,
        range=10.0,
        delta_x=1.0,
        margin=0.0,
    )


def test_read_unwritten_bucket_returns_default_memory_value():
    memory = TabularMemory.of(_params(default_memory_value=7.0))
    assert memory.read(3) == pytest.approx(7.0)


def test_write_then_read_returns_written_value():
    memory = TabularMemory.of(_params())
    memory.write(3, 1.25)
    assert memory.read(3) == pytest.approx(1.25)


def test_write_overwrites_existing_bucket_value():
    memory = TabularMemory.of(_params())
    memory.write(3, 1.0)
    memory.write(3, 2.0)
    assert memory.read(3) == pytest.approx(2.0)


def test_size_counts_distinct_written_buckets_only():
    memory = TabularMemory.of(_params())
    memory.write(0, 1.0)
    memory.write(1, 2.0)
    memory.write(0, 3.0)  # overwrite -> not a new bucket
    assert memory.size() == 2


def test_size_is_zero_for_fresh_memory():
    memory = TabularMemory.of(_params())
    assert memory.size() == 0
