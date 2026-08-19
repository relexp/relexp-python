"""Tests for the NEW ``core.foundation.gadget.timer.CpuTimer`` port.

Java reference: core.foundation.gadget.timer.CpuTimer
(C:\\JavaCode\\relexp-java\\src\\main\\java\\core\\foundation\\gadget\\timer\\CpuTimer.java).

Flagged as a genuinely new core dependency by ch14-analysis.md section 4:
unlike chapters 12/13 where a timer would only ever be log-only,
chapters.ch14.domain.planner.Planner's two-phase retry logic
(Planner.plan -> doPlanningTry with the SECOND-try predicate) uses
``PlanningStatus.isTimeExceeded(maxTimeInMs)`` -- which reads
``timer.absoluteProgressInMillis()`` -- as an actual STOPPING CONDITION,
not just a diagnostic. A faithful port needs a real wall-clock timer.

Java API: ``CpuTimer()`` (unbounded, ``timeBudgetMillis = Long.MAX_VALUE``),
``newWithTimeBudgetInMilliSec(budget)``, ``empty()`` (alias for the
no-arg ctor), ``reset()`` (restarts the clock), ``isTimeExceeded()``
(``now > startTimeMillis + timeBudgetMillis``, i.e. the BUDGET check
compares against the CONSTRUCTOR-supplied ``timeBudgetMillis``, not an
externally-passed argument -- ``Planner``/``PlanningStatus`` instead call
their OWN ``isTimeExceeded(timeMaxInMs)`` on ``PlanningStatus``, which
re-derives the check from ``timer.absoluteProgressInMillis() >
timeMaxInMs`` using an EXTERNALLY supplied budget every time, ignoring
the timer's own internal ``timeBudgetMillis`` entirely -- so
``CpuTimer.isTimeExceeded()`` itself is never actually called by this
chapter's production code, only ``absoluteProgressInMillis()`` is; still
worth porting ``is_time_exceeded`` for structural/API parity, per the
analysis's "trivial to include for parity" note),
``absoluteProgressInMillis()`` (elapsed ms since last ``reset()``),
``timeInSecondsAsString()``.

Assumed module path: ``src/core/gadget/timer/cpu_timer.py``
(``CpuTimer()`` / ``CpuTimer(time_budget_millis=...)``,
``CpuTimer.new_with_time_budget_in_milli_sec(budget_millis)``,
``CpuTimer.empty()``, ``.reset()``, ``.is_time_exceeded()``,
``.absolute_progress_in_millis() -> int``,
``.time_in_seconds_as_string() -> str``), built on ``time.perf_counter()``
(monotonic, unaffected by wall-clock adjustments -- an equivalent,
slightly BETTER choice than Java's ``System.currentTimeMillis()`` for
this use, not a behavioral regression per CLAUDE.md's "prefer idiomatic
Python" guidance).

Timing assertions below use generous margins (per ch14-analysis.md
section 10's flakiness warning about wall-clock-dependent tests) to stay
robust on slow/loaded CI machines.
"""
import time

import pytest

from src.core.gadget.timer.cpu_timer import CpuTimer


def test_new_timer_has_near_zero_elapsed_progress():
    timer = CpuTimer.empty()
    assert timer.absolute_progress_in_millis() < 50


def test_absolute_progress_increases_as_time_passes():
    timer = CpuTimer.empty()
    time.sleep(0.05)
    assert timer.absolute_progress_in_millis() >= 40


def test_reset_restarts_the_clock():
    timer = CpuTimer.empty()
    time.sleep(0.05)
    timer.reset()
    assert timer.absolute_progress_in_millis() < 40


def test_is_time_exceeded_false_before_the_budget_elapses():
    timer = CpuTimer.new_with_time_budget_in_milli_sec(1000)
    assert timer.is_time_exceeded() is False


def test_is_time_exceeded_true_once_the_budget_has_elapsed():
    timer = CpuTimer.new_with_time_budget_in_milli_sec(10)
    time.sleep(0.1)
    assert timer.is_time_exceeded() is True


def test_empty_timer_has_an_effectively_unbounded_budget():
    """Java's no-arg constructor uses Long.MAX_VALUE as the time budget --
    a freshly-created empty timer should never report time-exceeded."""
    timer = CpuTimer.empty()
    assert timer.is_time_exceeded() is False


def test_time_in_seconds_as_string_reflects_elapsed_seconds():
    timer = CpuTimer.empty()
    time.sleep(0.05)
    text = timer.time_in_seconds_as_string()
    assert float(text) >= 0.0
