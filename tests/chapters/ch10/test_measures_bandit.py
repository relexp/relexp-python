"""Tests for chapters.ch10.plotting.MeasuresBandit.get_measures.

Java reference: chapters.ch10.plotting.MeasuresBandit
(C:\\JavaCode\\relexp-java\\src\\main\\java\\chapters\\ch10\\plotting\\MeasuresBandit.java).

No direct Java test exists for ``getMeasures`` alone (only exercised
indirectly through ``TrainerBandit``/``TestTrainerBandit``). Added per
this agent's spec since a translation slip here would silently corrupt
every recorded measure without any test noticing.

getMeasures(experiences, gradLog, probArray): asserts exactly one
experience (bandit episodes are always single-step, ch10-analysis.md
section 6), then builds sum_rewards from that one experience's reward,
prob_left/prob_right from probArray, grad_log_left/grad_log_right from
gradLog.

Assumed module path: ``src/chapters/ch10/plotting/measures_bandit.py``,
dataclass ``MeasuresBandit`` + a static ``get_measures(experiences,
grad_log, prob_array) -> MeasuresBandit``.
"""
import pytest

from src.chapters.ch10.bandit.domain.environment.action_bandit import ActionBandit
from src.chapters.ch10.bandit.domain.environment.step_return_bandit import StepReturnBandit
from src.chapters.ch10.bandit.domain.trainer.experience_bandit import ExperienceBandit
from src.chapters.ch10.plotting.measures_bandit import MeasuresBandit
from src.chapters.ch10.plotting.measures_bandit_enum import MeasuresBanditEnum


def test_get_measures_reads_reward_from_the_single_experience():
    experience = ExperienceBandit(ActionBandit.LEFT, StepReturnBandit(reward=1.0, is_coin=True))
    measures = MeasuresBandit.get_measures([experience], grad_log=[0.1, -0.1], prob_array=[0.6, 0.4])
    assert measures.sum_rewards == pytest.approx(1.0)
    assert measures.prob_left == pytest.approx(0.6)
    assert measures.prob_right == pytest.approx(0.4)
    assert measures.grad_log_left == pytest.approx(0.1)
    assert measures.grad_log_right == pytest.approx(-0.1)


def test_get_measures_rejects_anything_but_a_single_experience():
    """Bandit episodes are always exactly one step
    (ch10-analysis.md section 6) -- this must be an explicit guard, not
    silently tolerated (e.g. by reading only the first of many)."""
    experience = ExperienceBandit(ActionBandit.LEFT, StepReturnBandit(reward=1.0, is_coin=True))
    with pytest.raises(ValueError):
        MeasuresBandit.get_measures([experience, experience], grad_log=[0.1, -0.1], prob_array=[0.5, 0.5])
    with pytest.raises(ValueError):
        MeasuresBandit.get_measures([], grad_log=[0.1, -0.1], prob_array=[0.5, 0.5])


def test_sumrewards_enum_reads_sum_rewards_field():
    experience = ExperienceBandit(ActionBandit.RIGHT, StepReturnBandit(reward=0.0, is_coin=False))
    measures = MeasuresBandit.get_measures([experience], grad_log=[-0.4, 0.4], prob_array=[0.3, 0.7])
    assert MeasuresBanditEnum.SUMREWARDS.map_function(measures) == pytest.approx(0.0)
    assert MeasuresBanditEnum.PROBLEFT.map_function(measures) == pytest.approx(0.3)
