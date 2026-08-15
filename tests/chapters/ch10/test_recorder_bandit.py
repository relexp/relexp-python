"""Tests for chapters.ch10.bandit.domain.trainer.RecorderBandit and
chapters.ch10.plotting.MeasuresBandit / MeasuresBanditEnum.

Java references:
chapters.ch10.bandit.domain.trainer.RecorderBandit
(C:\\JavaCode\\relexp-java\\src\\main\\java\\chapters\\ch10\\bandit\\domain\\trainer\\RecorderBandit.java),
chapters.ch10.plotting.MeasuresBandit
(...\\chapters\\ch10\\plotting\\MeasuresBandit.java),
translated from
C:\\JavaCode\\relexp-java\\src\\test\\java\\chapters\\ch10\\TestRecorderBandit.java.

Accumulates one ``MeasuresBandit`` snapshot per training step; maps the
recorded history into per-measure trajectories for plotting.

Java's ``m1.withSumRewards(20)`` (Lombok ``@With``-generated wither) is
translated to Python's ``dataclasses.replace(m1, sum_rewards=20)``
idiom, per this codebase's established "copy with one field changed"
pattern (ch9-test-notes.md).

Assumed module paths:
``src/chapters/ch10/bandit/domain/trainer/recorder_bandit.py`` -- class
``RecorderBandit`` with ``.empty()``, ``.add(measures)``, ``.is_empty()``,
``.size()``, ``.clear()``, ``.trajectory(measure_enum) -> list[float]``.
``src/chapters/ch10/plotting/measures_bandit.py`` -- dataclass
``MeasuresBandit(sum_rewards, prob_left, prob_right, grad_log_left,
grad_log_right)``.
``src/chapters/ch10/plotting/measures_bandit_enum.py`` --
``MeasuresBanditEnum`` (SUMREWARDS/PROBLEFT/PROBRIGHT/GRADLOGLEFT/
GRADLOGRIGHT).
"""
import dataclasses

import pytest

from src.chapters.ch10.bandit.domain.trainer.recorder_bandit import RecorderBandit
from src.chapters.ch10.plotting.measures_bandit import MeasuresBandit
from src.chapters.ch10.plotting.measures_bandit_enum import MeasuresBanditEnum


@pytest.fixture
def recorder_bandit():
    return RecorderBandit.empty()


def test_empty_recorder_bandit(recorder_bandit):
    assert recorder_bandit.is_empty()


def test_add_measures_bandit(recorder_bandit):
    m1 = MeasuresBandit(sum_rewards=10, prob_left=0.5, prob_right=0.5,
                         grad_log_left=0.1, grad_log_right=0.2)
    recorder_bandit.add(m1)
    recorder_bandit.add(dataclasses.replace(m1, sum_rewards=20))
    traj_g = recorder_bandit.trajectory(MeasuresBanditEnum.SUMREWARDS)
    assert recorder_bandit.size() == 2
    assert traj_g[0] == pytest.approx(10)
    assert traj_g[1] == pytest.approx(20)


def test_clear_empties_the_recorder(recorder_bandit):
    m1 = MeasuresBandit(sum_rewards=1, prob_left=0.5, prob_right=0.5,
                         grad_log_left=0.0, grad_log_right=0.0)
    recorder_bandit.add(m1)
    assert not recorder_bandit.is_empty()
    recorder_bandit.clear()
    assert recorder_bandit.is_empty()
    assert recorder_bandit.size() == 0


def test_trajectory_prob_right_re_derives_prob_left_from_prob_right():
    """MeasuresBanditEnum.PROBRIGHT maps `1 - probRight`, i.e. re-derives
    prob-left from prob-right rather than reading probLeft directly
    (ch10-analysis.md section 2) -- a meaningful transform since the two
    probabilities sum to 1, kept for parity with Java's chart labeling."""
    m1 = MeasuresBandit(sum_rewards=1, prob_left=0.3, prob_right=0.7,
                         grad_log_left=0.0, grad_log_right=0.0)
    recorder = RecorderBandit.empty()
    recorder.add(m1)
    traj = recorder.trajectory(MeasuresBanditEnum.PROBRIGHT)
    assert traj[0] == pytest.approx(1 - 0.7)


def test_trajectory_grad_log_right_is_read_directly_not_transformed():
    """DEVIATION FROM JAVA (flagged in ch10-analysis.md section 10 as a
    likely copy-paste bug): Java's MeasuresBanditEnum.GRADLOGRIGHT maps
    `1 - gradLogRight`, which has no meaningful interpretation for a
    gradient (unlike probabilities, a gradient value and its
    action-complement do not sum to 1). This translation reads
    grad_log_right directly instead of silently replicating the
    suspected bug -- see ch10-test-notes.md for the explicit decision."""
    m1 = MeasuresBandit(sum_rewards=1, prob_left=0.5, prob_right=0.5,
                         grad_log_left=0.4, grad_log_right=-0.4)
    recorder = RecorderBandit.empty()
    recorder.add(m1)
    traj = recorder.trajectory(MeasuresBanditEnum.GRADLOGRIGHT)
    assert traj[0] == pytest.approx(-0.4)


def test_trajectory_grad_log_left_reads_field_directly():
    m1 = MeasuresBandit(sum_rewards=1, prob_left=0.5, prob_right=0.5,
                         grad_log_left=0.33, grad_log_right=-0.33)
    recorder = RecorderBandit.empty()
    recorder.add(m1)
    traj = recorder.trajectory(MeasuresBanditEnum.GRADLOGLEFT)
    assert traj[0] == pytest.approx(0.33)
