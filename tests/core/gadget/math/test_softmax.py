"""Tests for the new ``core.foundation.gadget.math.SoftMax``.

Java reference: core.foundation.gadget.math.SoftMax
(C:\\JavaCode\\relexp-java\\src\\main\\java\\core\\foundation\\gadget\\math\\SoftMax.java)

No direct Java test exists for this class -- it is exercised only
indirectly through chapter 10's ``TestAgentBandit``/``TestTrainerBandit``.
Per ch10-analysis.md sections 4/6/9, this is a required new CORE
dependency (``AgentBandit.actionProbabilities()``), numerically-stable
softmax:

    max_x   = max(input)
    output_i = exp(input_i - max_x) / sum_j(exp(input_j - max_x))

The max-subtraction is preserved deliberately (not simplified to a naive
``exp(x)/sum(exp(x))``) since it is what keeps the function numerically
stable for large inputs -- see
``test_softmax_matches_naive_formula_but_stays_finite_for_large_inputs``
below, which would fail with an "overflow -> nan" naive implementation
for large enough inputs, while the max-subtracted formula stays finite.

Assumed module path: ``src/core/gadget/math/softmax.py``, function
``softmax(values: Sequence[float]) -> list[float]``.
"""
import math

import pytest

from src.core.gadget.math.softmax import softmax


def test_softmax_of_equal_inputs_is_uniform():
    result = softmax([1.0, 1.0])
    assert result[0] == pytest.approx(0.5)
    assert result[1] == pytest.approx(0.5)


def test_softmax_sums_to_one():
    result = softmax([3.0, 1.0, 0.2])
    assert sum(result) == pytest.approx(1.0, rel=1e-9)


def test_softmax_higher_input_gets_higher_probability():
    result = softmax([3.0, 1.0])
    assert result[0] > result[1]


def test_softmax_matches_hand_worked_example_from_ch10_analysis():
    """probArray=[0.7311,0.2689] is the softmax of roughly z=[1,0]
    (ch10-analysis.md section 6's worked-example fixture, reused here as
    an independent softmax check)."""
    result = softmax([1.0, 0.0])
    assert result[0] == pytest.approx(0.7311, abs=1e-4)
    assert result[1] == pytest.approx(0.2689, abs=1e-4)


def test_softmax_is_shift_invariant():
    """Adding a constant to every input must not change the output --
    the defining property that the max-subtraction trick relies on."""
    base = softmax([2.0, -1.0, 0.5])
    shifted = softmax([2.0 + 100.0, -1.0 + 100.0, 0.5 + 100.0])
    for b, s in zip(base, shifted):
        assert b == pytest.approx(s, rel=1e-9)


def test_softmax_matches_naive_formula_but_stays_finite_for_large_inputs():
    """A naive exp(x)/sum(exp(x)) implementation overflows to inf/nan
    around x~710 in float64; the max-subtracted formula must stay finite
    and correctly normalized even for very large (but not pathological)
    shared-scale inputs."""
    values = [800.0, 799.0, 798.0]
    result = softmax(values)
    assert all(math.isfinite(v) for v in result)
    assert sum(result) == pytest.approx(1.0, rel=1e-6)
    # Matches the shift-invariant small-scale equivalent exactly.
    small = softmax([2.0, 1.0, 0.0])
    for r, s in zip(result, small):
        assert r == pytest.approx(s, rel=1e-6)
