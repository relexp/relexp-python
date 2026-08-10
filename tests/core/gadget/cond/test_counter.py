"""Tests for the new ``core.foundation.gadget.cond.Counter``.

Java reference: core.foundation.gadget.cond.Counter
(C:\\JavaCode\\relexp-java\\src\\main\\java\\core\\foundation\\gadget\\cond\\Counter.java)

A plain mutable counter: ``count`` starts at 0, ``minCount``/``maxCount``
bound it. ``increase()`` (count++), ``reset()`` (back to 0, NOT
``minCount``), ``isExceeded()``/``isNotExceeded()`` (``count >=
maxCount``), ``isBelowMinCount()`` (``count < minCount``),
``ofMaxCount(max)`` (``new Counter(0, max)``), ``empty()`` (``new
Counter(0, 0)``).

ch4-analysis.md section 10 (verified directly against the Java source)
flags a real quirk worth pinning: ``empty()`` has ``maxCount=0``, so it is
IMMEDIATELY "exceeded" (``isNotExceeded() == False``) from construction --
not an unbounded/never-exceeded counter, despite the name "empty"
suggesting otherwise. This matters if ``empty()`` is ever reused as a
step/episode cap rather than purely as a diagnostic tally (its only
current Java use, in ``TestStartStateSupplierRoadXPos1AnyLane``, never
calls ``isExceeded()``, so the quirk is latent there).

No direct Java test exists; added per this agent's spec ("episode
reset... failure to reset episodes"). This is the primitive
``StepAndEpisCounter``/``TrainerGridDependencies`` build the step/episode
caps on top of (see test_step_and_epis_counter.py,
test_trainer_grid_dependencies.py's step-cap tests).
"""
import pytest

from src.core.gadget.cond.counter import Counter


def test_new_counter_starts_at_zero():
    counter = Counter.of_max_count(5)
    assert counter.count == 0


def test_increase_increments_the_count():
    counter = Counter.of_max_count(5)
    counter.increase()
    counter.increase()
    assert counter.count == 2


def test_reset_returns_to_zero_not_min_count():
    counter = Counter(min_count=2, max_count=5)
    counter.increase()
    counter.increase()
    counter.increase()
    counter.reset()
    assert counter.count == 0


def test_is_not_exceeded_true_below_max_count():
    counter = Counter.of_max_count(3)
    counter.increase()
    assert counter.is_not_exceeded() is True
    assert counter.is_exceeded() is False


def test_is_exceeded_true_once_count_reaches_max_count():
    counter = Counter.of_max_count(3)
    counter.increase()
    counter.increase()
    counter.increase()
    assert counter.is_exceeded() is True
    assert counter.is_not_exceeded() is False


def test_is_below_min_count():
    counter = Counter(min_count=2, max_count=10)
    assert counter.is_below_min_count() is True
    counter.increase()
    counter.increase()
    assert counter.is_below_min_count() is False


def test_of_max_count_starts_unexceeded_for_a_positive_max():
    counter = Counter.of_max_count(5)
    assert counter.is_not_exceeded() is True


def test_empty_is_immediately_exceeded():
    """Documented Java quirk: Counter.empty() == Counter(0, 0), so it is
    exceeded from the moment it is constructed -- 'empty' does not mean
    'unbounded'."""
    counter = Counter.empty()
    assert counter.is_exceeded() is True
    assert counter.is_not_exceeded() is False


def test_empty_can_still_be_used_as_a_plain_tally():
    """Matches the counter's actual (only) Java use site
    (TestStartStateSupplierRoadXPos1AnyLane): increase()/count are used
    without ever consulting isExceeded()."""
    counter = Counter.empty()
    for _ in range(5):
        counter.increase()
    assert counter.count == 5
