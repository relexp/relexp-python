"""Tests for the new ``chapters.ch8.factory.trainer_parameters_factory``.

Java reference: chapters.ch8.factory.TrainerParametersFactory
(C:\\JavaCode\\relexp-java\\src\\main\\java\\chapters\\ch8\\factory\\TrainerParametersFactory.java).

No dedicated Java test file exists -- every ch8 Java test that needs
trainer parameters calls ``TrainerParametersFactory.forRunning()``
directly, since (per ch8-analysis.md section 7/10) this factory has NO
``forTest()`` lightweight counterpart at all.

**The central thing this test file pins down** (ch8-analysis.md section 6,
"Two-timescale learning rate structure is easy to collapse by accident"):
of the three ``LogarithmicDecay``-backed schedules built from
``forRunning()``, only ONE actually decays.
``learning_rate_action_value_start_end`` and
``prob_random_action_start_end`` are both CONSTANT (``start == end`` --
``(0.01, 0.01)`` and ``(0.3, 0.3)`` respectively); only
``learning_rate_reward_average_start_end`` decays, and by 10x
(``(0.01, 0.001)``). A translator skimming for "the decay schedule" could
easily assume all three behave identically since they're all built
through the same ``LogarithmicDecay.of(...)`` call in
``TrainerDepFactory`` -- the VALUES, not the code structure, are what
make two of the three effectively constant.
"""
import pytest

from src.chapters.ch8.factory import trainer_parameters_factory


def test_constants_match_java():
    assert trainer_parameters_factory.PROB_RAND_ACTION == pytest.approx(0.3)
    assert trainer_parameters_factory.LR_AV == pytest.approx(0.01)
    assert trainer_parameters_factory.LR_AVGREWARD_START == pytest.approx(0.01)
    assert trainer_parameters_factory.LR_AVGREWARD_END == pytest.approx(0.001)


def test_for_running_learning_rate_action_value_is_constant_not_decaying():
    tp = trainer_parameters_factory.for_running()
    start, end = tp.learning_rate_action_value_start_end
    assert start == pytest.approx(end)
    assert start == pytest.approx(0.01)


def test_for_running_prob_random_action_is_constant_not_decaying():
    tp = trainer_parameters_factory.for_running()
    start, end = tp.prob_random_action_start_end
    assert start == pytest.approx(end)
    assert start == pytest.approx(0.3)


def test_for_running_learning_rate_reward_average_decays_by_a_factor_of_ten():
    tp = trainer_parameters_factory.for_running()
    start, end = tp.learning_rate_reward_average_start_end
    assert start == pytest.approx(0.01)
    assert end == pytest.approx(0.001)
    assert start > end


def test_only_the_reward_average_learning_rate_actually_decays():
    """Direct assertion of the two-timescale structure: exactly one of
    the three schedules has start != end."""
    tp = trainer_parameters_factory.for_running()
    schedules = [
        tp.learning_rate_action_value_start_end,
        tp.learning_rate_reward_average_start_end,
        tp.prob_random_action_start_end,
    ]
    n_decaying = sum(1 for start, end in schedules if abs(start - end) > 1e-9)
    assert n_decaying == 1
