"""Tests for MemoryFitterOutput -- the delta-rule fitter at the heart of
chapter 2.

Java reference: chapters.ch2.domain.fitting.MemoryFitterOutput
(C:\\JavaCode\\relexp-java\\src\\main\\java\\chapters\\ch2\\domain\\fitting\\MemoryFitterOutput.java)

Core update rule (must be preserved exactly, per ch2-analysis.md section
6):

    error = target - memory[bucket]
    memory[bucket] = memory[bucket] + learning_rate * error

applied once per training sample per call to ``fit(data)``.

Asymmetric out-of-range handling (must be preserved, per ch2-analysis.md
section 6): ``fit`` silently *skips* samples whose input has no bucket
(Java logs and continues -- translated here as "does not raise and does
not touch any bucket"), whereas ``read`` *raises* for an input with no
bucket (Java: ``Preconditions.checkArgument``; Python: expected to raise
``ValueError``, consistent with how other chapters commonly translate
Java precondition failures).

``MemoryFitterOutput`` is expected to expose ``.of(bucket_finder,
parameters)``, ``.fit(data)``, ``.read(value)`` and a ``.memory``
attribute (a ``TabularMemory``) so callers such as
``FitterFunctionOutput.get_memory()`` can delegate to it directly.
"""
import pytest

from src.chapters.ch2.domain.fitting.fitting_parameters import FittingParameters
from src.chapters.ch2.domain.fitting.memory_fitter import MemoryFitterOutput
from src.core.gadget.math.bucket_finder import BucketFinder
from src.core.gadget.training.train_data import TrainData


def _make_fitter(learning_rate=0.5, default_memory_value=0.0):
    params = FittingParameters(
        learning_rate=learning_rate,
        nof_iterations=1,
        default_memory_value=default_memory_value,
        range=10.0,
        delta_x=1.0,
        margin=0.0,
    )
    finder = BucketFinder.closed(-10.0, 10.0, 1.0)
    return MemoryFitterOutput.of(finder, params)


def test_unseen_bucket_read_returns_default_memory_value():
    fitter = _make_fitter(default_memory_value=0.0)
    assert fitter.read(0.0) == pytest.approx(0.0)


def test_single_fit_applies_delta_rule_update():
    fitter = _make_fitter(learning_rate=0.5)
    data = TrainData.empty()
    data.add_list_in([0.0], 1.0)
    fitter.fit(data)
    # error = 1.0 - 0.0 = 1.0; new = 0.0 + 0.5 * 1.0 = 0.5
    assert fitter.read(0.0) == pytest.approx(0.5)


def test_repeated_fit_converges_by_the_delta_rule_closed_form():
    """w_n = target - (target - w_0) * (1 - lr)^n for a fixed single-sample
    target; this pins down update ordering (error computed against the
    OLD value before writing) and correct learning-rate placement."""
    fitter = _make_fitter(learning_rate=0.1)
    data = TrainData.empty()
    data.add_list_in([0.0], 1.0)
    for _ in range(3):
        fitter.fit(data)
    expected = 1.0 - (1.0 - 0.0) * (0.9 ** 3)
    assert fitter.read(0.0) == pytest.approx(expected, abs=1e-9)


def test_fit_skips_out_of_range_sample_without_raising():
    fitter = _make_fitter()
    data = TrainData.empty()
    data.add_list_in([100.0], 1.0)  # outside the closed [-10, 10] range
    fitter.fit(data)  # must not raise
    assert fitter.memory.size() == 0


def test_read_out_of_range_raises():
    fitter = _make_fitter()
    with pytest.raises(ValueError):
        fitter.read(100.0)


def test_fit_only_updates_the_bucket_the_sample_falls_into():
    fitter = _make_fitter(learning_rate=0.5, default_memory_value=0.0)
    data = TrainData.empty()
    data.add_list_in([0.0], 1.0)
    fitter.fit(data)
    assert fitter.read(0.0) == pytest.approx(0.5)
    assert fitter.read(5.0) == pytest.approx(0.0)  # untouched bucket keeps default


def test_fit_processes_multiple_samples_in_one_call_independently():
    fitter = _make_fitter(learning_rate=1.0)  # lr=1 -> single update matches target exactly
    data = TrainData.empty()
    data.add_list_in([-10.0], 0.0)
    data.add_list_in([0.0], 0.5)
    data.add_list_in([10.0], 1.0)
    fitter.fit(data)
    assert fitter.read(-10.0) == pytest.approx(0.0)
    assert fitter.read(0.0) == pytest.approx(0.5)
    assert fitter.read(10.0) == pytest.approx(1.0)
    assert fitter.memory.size() == 3
