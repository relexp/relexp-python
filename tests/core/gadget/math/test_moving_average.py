"""Tests for the new shared ``core.gadget.math.MovingAverage``.

Java reference: core.foundation.gadget.math.MovingAverage
(C:\\JavaCode\\relexp-java\\src\\main\\java\\core\\foundation\\gadget\\math\\MovingAverage.java)

No direct Java test exists for this class (no TestMovingAverage.java under
src/test/java) -- per this agent's spec ("add small behavioral tests when
important behavior is insufficiently covered") and ch5-analysis.md
section 4/9, this is a new test written directly against the Java
source, since ``RunnerPolicyEvaluationDice`` (window 2500) and
``RunnerPlotErrorVersusIterationForSplittingPath`` (window 100) both
depend on it to smooth their raw per-fit error lists before plotting.

Java semantics (a fixed-length sliding window, growing then sliding):

    addValue(v):
        if filled(): deque.removeFirst()   # window already at lengthWindow
        deque.addLast(v)
        return average()                    # mean of whatever is now in the window

    average(): 0 if the deque is empty (only possible before the first
               addValue call -- not reachable via getFiltered on a
               non-empty input list), else sum(deque) / len(deque)

    getFiltered(inList): map every element of inList through addValue,
               in order, returning the list of running (growing-then-
               sliding) window averages -- i.e. NOT simple truncation to
               every ``lengthWindow``-th point; every input element
               produces exactly one output element.

RL-relevance: this is purely a plotting-smoothing utility (no RL
semantics of its own), but its correctness matters for the MC-vs-TD
error-curve comparison plot to look right, so behavior is pinned exactly
against the Java formula rather than approximated.

Expected Python shape (mirrors this codebase's constructor + method
convention, e.g. ``LogarithmicDecay``): ``MovingAverage(length_window,
in_list)`` constructor, ``add_value(value: float) -> float``,
``average() -> float``, ``filled() -> bool``, ``get_filtered() ->
list[float]``.
"""
import pytest

from src.core.gadget.math.moving_average import MovingAverage


def test_average_of_empty_window_is_zero():
    ma = MovingAverage(3, [])
    assert ma.average() == pytest.approx(0.0)


def test_filled_is_false_before_window_reaches_length():
    ma = MovingAverage(3, [])
    assert not ma.filled()
    ma.add_value(1.0)
    ma.add_value(2.0)
    assert not ma.filled()


def test_filled_is_true_once_window_reaches_length():
    ma = MovingAverage(3, [])
    ma.add_value(1.0)
    ma.add_value(2.0)
    ma.add_value(3.0)
    assert ma.filled()


def test_add_value_returns_the_growing_average_before_the_window_fills():
    ma = MovingAverage(3, [])
    assert ma.add_value(2.0) == pytest.approx(2.0)          # window=[2]
    assert ma.add_value(4.0) == pytest.approx(3.0)           # window=[2,4]
    assert ma.add_value(6.0) == pytest.approx(4.0)           # window=[2,4,6]


def test_add_value_slides_the_window_once_full():
    """A 4th value on a length-3 window must EVICT the oldest (2.0), not
    just extend an ever-growing average -- catches a translation bug that
    forgets to pop before pushing once ``filled()``."""
    ma = MovingAverage(3, [])
    ma.add_value(2.0)
    ma.add_value(4.0)
    ma.add_value(6.0)
    result = ma.add_value(12.0)   # window becomes [4,6,12], not [2,4,6,12]
    assert result == pytest.approx((4.0 + 6.0 + 12.0) / 3)


def test_get_filtered_produces_one_output_per_input_element():
    ma = MovingAverage(2, [1.0, 2.0, 3.0, 4.0])
    filtered = ma.get_filtered()
    assert len(filtered) == 4


def test_get_filtered_matches_hand_computed_running_window_average():
    # window length 2 over [1,2,3,4]:
    #   after 1 -> [1]        avg=1.0
    #   after 2 -> [1,2]      avg=1.5
    #   after 3 -> [2,3]      avg=2.5   (1 evicted)
    #   after 4 -> [3,4]      avg=3.5   (2 evicted)
    ma = MovingAverage(2, [1.0, 2.0, 3.0, 4.0])
    assert ma.get_filtered() == pytest.approx([1.0, 1.5, 2.5, 3.5])


def test_get_filtered_on_a_constant_list_returns_the_same_constant():
    ma = MovingAverage(5, [7.0] * 10)
    filtered = ma.get_filtered()
    assert filtered == pytest.approx([7.0] * 10)


def test_window_length_larger_than_input_never_slides():
    """If the window never fills, every output is just the running mean
    of everything seen so far -- no eviction should occur."""
    ma = MovingAverage(100, [1.0, 2.0, 3.0])
    filtered = ma.get_filtered()
    assert filtered == pytest.approx([1.0, 1.5, 2.0])


def test_get_filtered_on_empty_input_returns_empty_list():
    ma = MovingAverage(3, [])
    assert ma.get_filtered() == []
