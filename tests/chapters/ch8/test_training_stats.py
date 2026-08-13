"""Tests for the new ``chapters.ch8.domain.trainer.TrainingStats``.

Java reference: chapters.ch8.domain.trainer.core.TrainingStats
(C:\\JavaCode\\relexp-java\\src\\main\\java\\chapters\\ch8\\domain\\trainer\\core\\TrainingStats.java).

No dedicated Java test file exists (exercised only indirectly through
``TrainerParking.train()``). Added directly per this agent's spec
("value updates", "learning-rate behavior") because this class's three
running accumulators are each a DIFFERENT kind of aggregate despite
looking superficially similar (ch8-analysis.md section 2):

* ``reward_sum()`` -- plain cumulative sum over the WHOLE run so far
  (not windowed/per-episode, since the task is continuing).
* ``reward_average()`` -- an incremental estimate encoded as a running
  SUM of small per-step increments (``dar = lr_reward_avg(t) * tdError``)
  -- i.e. ``R_avg <- R_avg + increment``, NOT a mean/count ratio.
* ``mean_n_occup()`` -- a genuinely expanding-window MEAN (sum / count)
  over every occupancy value added so far, unlike the other two.

Conflating these (e.g. implementing ``reward_average`` as a mean instead
of an accumulating sum) would silently break the differential-Sarsa
average-reward estimate the whole chapter is built around.
"""
import pytest

from src.chapters.ch8.domain.trainer.training_stats import TrainingStats


def test_empty_stats_start_at_zero():
    stats = TrainingStats.empty()
    assert stats.reward_sum() == pytest.approx(0.0)
    assert stats.reward_average() == pytest.approx(0.0)


def test_reward_sum_accumulates_raw_reward_across_the_whole_run():
    stats = TrainingStats.empty()
    stats.update(reward=1.0, delta_avg_reward=0.0, n_occupied=0)
    stats.update(reward=2.0, delta_avg_reward=0.0, n_occupied=0)
    stats.update(reward=-0.5, delta_avg_reward=0.0, n_occupied=0)
    assert stats.reward_sum() == pytest.approx(2.5)


def test_reward_average_is_an_accumulating_sum_of_increments_not_a_mean():
    """reward_average() must equal the RUNNING SUM of every
    delta_avg_reward passed to update() so far -- not the mean of the
    raw rewards, and not reset between calls."""
    stats = TrainingStats.empty()
    stats.update(reward=100.0, delta_avg_reward=0.01, n_occupied=0)
    assert stats.reward_average() == pytest.approx(0.01)
    stats.update(reward=100.0, delta_avg_reward=0.02, n_occupied=0)
    assert stats.reward_average() == pytest.approx(0.03)
    stats.update(reward=-50.0, delta_avg_reward=-0.005, n_occupied=0)
    assert stats.reward_average() == pytest.approx(0.025)


def test_reward_average_can_go_negative():
    stats = TrainingStats.empty()
    stats.update(reward=0.0, delta_avg_reward=-1.0, n_occupied=0)
    assert stats.reward_average() == pytest.approx(-1.0)


def test_mean_n_occup_is_a_genuinely_expanding_window_mean():
    stats = TrainingStats.empty()
    stats.update(reward=0.0, delta_avg_reward=0.0, n_occupied=0)
    stats.update(reward=0.0, delta_avg_reward=0.0, n_occupied=4)
    stats.update(reward=0.0, delta_avg_reward=0.0, n_occupied=8)
    assert stats.mean_n_occup() == pytest.approx(4.0)  # (0 + 4 + 8) / 3


def test_mean_n_occup_reflects_the_whole_history_not_a_moving_window():
    """As more (small) values arrive, the cumulative mean keeps moving
    toward them but never forgets earlier values entirely -- unlike a
    fixed-size moving-average window."""
    stats = TrainingStats.empty()
    for _ in range(3):
        stats.update(reward=0.0, delta_avg_reward=0.0, n_occupied=10)
    stats.update(reward=0.0, delta_avg_reward=0.0, n_occupied=0)
    # mean of [10, 10, 10, 0] = 30/4 = 7.5, not simply the latest value (0)
    # nor only the latest window.
    assert stats.mean_n_occup() == pytest.approx(7.5)
