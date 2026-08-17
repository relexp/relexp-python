"""Tests for chapters.ch12's ``TrainerDependencies`` / ``TrainerDependenciesFactory``.

Java reference: chapters.ch12.domain.inv_pendulum.trainer.core.TrainerDependencies /
chapters.ch12.factory.TrainerDependenciesFactory
(C:\\JavaCode\\relexp-java\\src\\main\\java\\chapters\\ch12\\domain\\inv_pendulum\\trainer\\core\\TrainerDependencies.java,
C:\\JavaCode\\relexp-java\\src\\main\\java\\chapters\\ch12\\factory\\TrainerDependenciesFactory.java),
translated from
C:\\JavaCode\\relexp-java\\src\\test\\java\\chapters\\ch12\\TestTrainerDependencies.java
(a trivial non-null smoke test in Java).

*** KNOWN JAVA BUG, REPRODUCED LITERALLY -- DO NOT "FIX" ***
(ch12-analysis.md sections 1/6/10; explicit instruction from this
chapter's translation plan). ``TrainerDependenciesFactory.createForTrainerRunning``
builds pendulum parameters via
``PendulumParametersFactory.createForTrainerRunningFailPenalty().withMaxTime(20)``
-- but ``PendulumParameters`` is an immutable record and the result of
``.withMaxTime(20)`` is never assigned back to anything, so the call is a
complete no-op. The environment actually used by ``createForTrainerRunning``
keeps ``maxTime=10`` (inherited from ``createForTrainerRunningFailPenalty``
-> ``createForTrainerTest``), NOT the apparently-intended 20.
``createForAnimation`` does NOT have this bug (its ``.withMaxTime(20)``
result IS correctly chained/assigned) -- so ``RunnerPendulumTrainer``
(via ``createForTrainerRunning``) and ``RunnerPendulumAnimation`` (via
``createForAnimation``) actually train with DIFFERENT episode-length caps,
10 vs. 20, despite using the "same" hyperparameter preset.

Assumed module paths: ``src/chapters/ch12/domain/inv_pendulum/trainer/trainer_dependencies_pendulum.py``
(``TrainerDependencies`` with ``.agent``, ``.environment``,
``.trainer_parameters``, ``.start_state_supplier``),
``src/chapters/ch12/factory/trainer_dependencies_factory.py``
(``create_for_test()``, ``create_for_trainer_test()``,
``create_for_trainer_running(hyper_parameters)``,
``create_for_animation(hyper_parameters)``),
``src/chapters/ch12/factory/hyper_parameters_pendulum.py``
(``FAIL_PEN_START_RANDOM`` preset -- the one actually used by both
``RunnerPendulumTrainer`` and ``RunnerPendulumAnimation``).
"""
import pytest

from src.chapters.ch12.factory.hyper_parameters_pendulum import FAIL_PEN_START_RANDOM
from src.chapters.ch12.factory.trainer_dependencies_factory import (
    create_for_animation,
    create_for_test,
    create_for_trainer_running,
)

BUGGY_MAX_TIME = 10.0
INTENDED_MAX_TIME = 20.0


def test_create_for_test_wires_all_fields_non_null():
    dependencies = create_for_test()
    assert dependencies.agent is not None
    assert dependencies.environment is not None
    assert dependencies.trainer_parameters is not None
    assert dependencies.start_state_supplier is not None


def test_create_for_trainer_running_max_time_stays_ten_due_to_discarded_with_max_time_call():
    """KNOWN JAVA BUG, reproduced literally (see module docstring):
    despite the apparent intent to raise maxTime to 20 for the real
    training runner, the discarded `.withMaxTime(20)` call means it stays
    at 10 (inherited from createForTrainerTest)."""
    dependencies = create_for_trainer_running(FAIL_PEN_START_RANDOM)
    assert dependencies.environment.parameters.max_time == pytest.approx(BUGGY_MAX_TIME)


def test_create_for_animation_correctly_applies_max_time_twenty():
    """createForAnimation does NOT have the discarded-call bug -- it is
    the one path in this chapter that actually reaches maxTime=20."""
    dependencies = create_for_animation(FAIL_PEN_START_RANDOM)
    assert dependencies.environment.parameters.max_time == pytest.approx(INTENDED_MAX_TIME)
