"""Tests for chapters.ch14's ``MeasuresCombLP``/``Recorder`` -- the
per-episode reward/step accumulator and the list-of-episodes recorder
that feeds ``RecorderPlotter``.

Java reference: chapters.ch14.plotting.{MeasuresCombLP,Recorder}
(C:\\JavaCode\\relexp-java\\src\\main\\java\\chapters\\ch14\\plotting\\),
translated from
C:\\JavaCode\\relexp-java\\src\\test\\java\\chapters\\ch14\\TestRecorder.java.

Behavior to preserve: ``MeasuresCombLP.add_reward(r)`` adds ``r`` to a
running sum AND increments a step count (both in one call);
``Recorder.trajectory(measure)`` maps ``measure``'s extractor over the
recorded episodes IN ORDER, one scalar per completed episode.

Per ch14-analysis.md section 4/10, this chapter's ``MeasuresCombLP`` is
recommended to be a plain chapter-local dataclass with a float field
(rather than porting Java's separate ``Accumulator`` wrapper class, which
has no behavior beyond "a mutable float" -- Java needs it only because
primitives aren't mutable by reference) -- a judgment call for
core-converter/chapter-converter, not re-litigated here; these tests
exercise only the PUBLIC ``MeasuresCombLP`` contract used by
``TestRecorder.java`` (``.add_reward``, ``.size()``), which holds
regardless of that internal choice.

Assumed module paths: ``src/chapters/ch14/plotting/measures_comb_lp.py``
(``MeasuresCombLP.empty()``, ``.add_reward(reward)``, ``.size() -> int``,
``.sum_rewards() -> float``, ``.count() -> int``,
``.count_as_double() -> float``), ``src/chapters/ch14/plotting/measures_comb_lp_enum.py``
(``MeasuresCombLPEnum.SUM_REWARDS`` -> ``sum_rewards()``,
``MeasuresCombLPEnum.N_STEPS`` -> ``count_as_double()``),
``src/chapters/ch14/plotting/recorder.py`` (``Recorder.empty()``,
``.add(measures)``, ``.trajectory(measure) -> list[float]``,
``.is_empty() -> bool``).
"""
import pytest

from src.chapters.ch14.plotting.measures_comb_lp import MeasuresCombLP
from src.chapters.ch14.plotting.measures_comb_lp_enum import MeasuresCombLPEnum
from src.chapters.ch14.plotting.recorder import Recorder


@pytest.fixture
def recorder():
    return Recorder.empty()


def test_add_reward_accumulates_sum_and_step_count(recorder):
    measures = MeasuresCombLP.empty()
    measures.add_reward(1.0)
    measures.add_reward(2.0)
    recorder.add(measures)

    assert measures.size() == 2
    assert recorder.trajectory(MeasuresCombLPEnum.SUM_REWARDS)[0] == pytest.approx(3.0, abs=0.0001)


def test_trajectory_returns_one_value_per_episode_in_order(recorder):
    measures1 = MeasuresCombLP.empty()
    measures1.add_reward(1.0)
    recorder.add(measures1)

    measures2 = MeasuresCombLP.empty()
    measures2.add_reward(2.0)
    recorder.add(measures2)

    trajectory = recorder.trajectory(MeasuresCombLPEnum.SUM_REWARDS)
    assert len(trajectory) == 2
    assert trajectory[0] == pytest.approx(1.0, abs=0.0001)
    assert trajectory[1] == pytest.approx(2.0, abs=0.0001)


def test_n_steps_trajectory_counts_add_reward_calls():
    recorder = Recorder.empty()
    measures = MeasuresCombLP.empty()
    for r in (1.0, -1.0, 5.0):
        measures.add_reward(r)
    recorder.add(measures)

    assert recorder.trajectory(MeasuresCombLPEnum.N_STEPS)[0] == pytest.approx(3.0)


def test_empty_recorder_is_empty():
    assert Recorder.empty().is_empty() is True
