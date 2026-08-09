"""Tests for the new shared ``core.gadget.math.LogarithmicDecay``.

Java reference: core.foundation.gadget.math.LogarithmicDecay
(C:\\JavaCode\\relexp-java\\src\\main\\java\\core\\foundation\\gadget\\math\\LogarithmicDecay.java)

No direct Java test exists for this class (there is no
TestLogarithmicDecay.java under src/test/java) -- per this agent's spec
("add small behavioral tests when important behavior is insufficiently
covered") and per ch3-analysis.md section 4 ("Reused by chapters 5, 6, 8,
10, 12 -- belongs in shared core... does not warrant... [skipping
translation]"), this is a new test written directly against the Java
source's formula, since both ch3's evaluator (learning-rate schedule) and
RunnerLogarithmicDecay (standalone demo) depend on it being exactly
right.

Formula (out(t) = e^C * e^(-gamma*t), fit from (outStart, outEnd,
timeEnd)):

    C = ln(outStart)
    gamma = -ln(max(1e-20, outEnd) / outStart) / timeEnd
    calc_out(time) = exp(C) * exp(-gamma * time)   [equivalently outStart * exp(-gamma*time)]

Validated preconditions (Java ``Preconditions.checkArgument``, translated
as ``ValueError`` per this codebase's established convention -- see
tests/chapters/ch2/test_function_fitter.py):

    timeEnd > 0                      (constructor)
    0 <= time <= timeEnd             (calc_out)

Expected Python shape: ``LogarithmicDecay(out_start, out_end, time_end)``
constructor, ``LogarithmicDecay.of(out_start, out_end, time_end)``
factory (matches this codebase's ``.of()`` convention), and
``calc_out(time: float) -> float``.

CH3-SPECIFIC BEHAVIOR WORTH PINNING (ch3-analysis.md section 6 and
section 10, "risk: effectively-constant learning rate is easy to
mistranslate as a bug"): chapter 3's evaluator uses
``LogarithmicDecay(0.01, 0.01, nFits)`` -- start == end -- which makes
``gamma == 0`` and the schedule DEGENERATE TO A CONSTANT 0.01 for every
``t``, even though the class supports genuine decay (as
RunnerLogarithmicDecay's 90/50/10-start examples demonstrate). This must
NOT be "fixed" to look more like a decaying schedule; see
test_start_equals_end_yields_a_constant_schedule below.
"""
import math

import pytest

from src.core.gadget.math.logarithmic_decay import LogarithmicDecay


def test_calc_out_at_time_zero_equals_out_start():
    decay = LogarithmicDecay.of(10.0, 0.1, 100.0)
    assert decay.calc_out(0) == pytest.approx(10.0)


def test_calc_out_at_time_end_equals_out_end():
    decay = LogarithmicDecay.of(10.0, 0.1, 100.0)
    assert decay.calc_out(100) == pytest.approx(0.1, rel=1e-9)


def test_calc_out_matches_closed_form_at_an_intermediate_time():
    out_start, out_end, time_end = 10.0, 0.1, 100.0
    decay = LogarithmicDecay.of(out_start, out_end, time_end)
    gamma = -math.log(out_end / out_start) / time_end
    expected = out_start * math.exp(-gamma * 37)
    assert decay.calc_out(37) == pytest.approx(expected, rel=1e-9)


def test_decay_is_monotonically_decreasing_when_start_exceeds_end():
    decay = LogarithmicDecay.of(90.0, 0.01, 200.0)
    values = [decay.calc_out(t) for t in range(0, 201, 20)]
    assert all(a > b for a, b in zip(values, values[1:]))


def test_start_equals_end_yields_a_constant_schedule():
    """Pins ch3's degenerate learning-rate case: LogarithmicDecay(0.01,
    0.01, nFits) must return exactly 0.01 for every valid time, not decay
    toward it."""
    decay = LogarithmicDecay.of(0.01, 0.01, 1000.0)
    for t in (0, 1, 250, 999, 1000):
        assert decay.calc_out(t) == pytest.approx(0.01)


def test_calc_out_accepts_int_and_float_time_equivalently():
    decay = LogarithmicDecay.of(10.0, 0.1, 100.0)
    assert decay.calc_out(50) == pytest.approx(decay.calc_out(50.0))


def test_calc_out_raises_for_negative_time():
    decay = LogarithmicDecay.of(10.0, 0.1, 100.0)
    with pytest.raises(ValueError):
        decay.calc_out(-1)


def test_calc_out_raises_for_time_beyond_time_end():
    decay = LogarithmicDecay.of(10.0, 0.1, 100.0)
    with pytest.raises(ValueError):
        decay.calc_out(101)


def test_constructor_raises_for_non_positive_time_end():
    with pytest.raises(ValueError):
        LogarithmicDecay.of(10.0, 0.1, 0.0)
    with pytest.raises(ValueError):
        LogarithmicDecay.of(10.0, 0.1, -5.0)
