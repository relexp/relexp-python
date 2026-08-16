"""Smoke tests for chapters.ch11's ``TrainerLunarMultiStep`` -- the full
per-episode train loop: roll out an episode, generate all its n-step
results up front (pre-update agent), then fit critic+actor once per step
IN STEP ORDER, recording one ``ProgressMeasures`` per episode.

Java reference: chapters.ch11.domain.trainer.core.TrainerLunarMultiStep
(C:\\JavaCode\\relexp-java\\src\\main\\java\\chapters\\ch11\\domain\\trainer\\core\\TrainerLunarMultiStep.java).
No Java test exercises ``train()`` end-to-end (ch11-analysis.md section 7);
added per CLAUDE.md/this agent's spec ("add small behavioral tests when
useful"). Kept intentionally small/fast (few episodes, few steps) --
CLAUDE.md: "Runner smoke tests should use small workloads where practical."

The animation-taking overload (``train(animation)`` in Java) is NOT
translated -- ch11-analysis.md section 2: animation is out of scope for
this port, and Python's ``train()`` needs no animation parameter at all.

Assumed module path: ``src/chapters/ch11/domain/trainer/trainer_lunar_multi_step.py``
(``TrainerLunarMultiStep.of(dependencies)`` with ``train() -> None``,
attributes ``dependencies`` and ``recorder`` (a
``RecorderProgressMeasures``)).
"""
import dataclasses

import pytest

from src.chapters.ch11.domain.agent.agent_lunar import AgentLunar
from src.chapters.ch11.domain.environment.environment_lunar import EnvironmentLunar
from src.chapters.ch11.domain.environment.start_state_suppliers import (
    StartStateSupplierRandomHeightZeroSpeed,
)
from src.chapters.ch11.domain.trainer.trainer_dependencies_lunar import TrainerDependencies
from src.chapters.ch11.domain.trainer.trainer_lunar_multi_step import TrainerLunarMultiStep
from src.chapters.ch11.factory.lunar_agent_params_factory import new_default as new_default_agent_params
from src.chapters.ch11.factory.lunar_env_params_factory import produce_default as produce_default_env
from src.chapters.ch11.factory.trainer_params_factory import new_default as new_default_trainer_params
from src.core.plotting_rl.progress_plotting.progress_measure_enum import ProgressMeasureEnum

N_EPISODES_SMOKE = 15


def _make_trainer(n_episodes=N_EPISODES_SMOKE, n_steps_max=20):
    ep = produce_default_env()
    ap = new_default_agent_params(ep)
    tp = dataclasses.replace(new_default_trainer_params(), n_episodes=n_episodes, n_steps_max=n_steps_max)
    dependencies = TrainerDependencies(
        agent=AgentLunar.zero_weights(ap, tp, ep),
        environment=EnvironmentLunar.create_default(),
        trainer_parameters=tp,
        start_state_supplier=StartStateSupplierRandomHeightZeroSpeed.create(ep),
    )
    return TrainerLunarMultiStep.of(dependencies)


def test_train_fills_the_recorder_with_one_entry_per_episode():
    trainer = _make_trainer()
    trainer.train()
    assert len(trainer.recorder.trajectory(ProgressMeasureEnum.RETURN)) == N_EPISODES_SMOKE
    assert len(trainer.recorder.trajectory(ProgressMeasureEnum.N_STEPS)) == N_EPISODES_SMOKE


def test_train_clears_the_recorder_on_a_repeated_call():
    trainer = _make_trainer()
    trainer.train()
    trainer.train()
    assert len(trainer.recorder.trajectory(ProgressMeasureEnum.RETURN)) == N_EPISODES_SMOKE


def test_train_moves_critic_weights_away_from_zero():
    """After a handful of episodes of falling-and-crashing rollouts, the
    critic must have been fitted at least once -- some visited state's
    value should no longer read exactly 0."""
    trainer = _make_trainer()
    state = trainer.dependencies.start_state()
    trainer.train()
    values = [trainer.dependencies.agent.read_critic(trainer.dependencies.start_state()) for _ in range(10)]
    assert any(abs(v) > 1e-9 for v in values) or abs(trainer.dependencies.agent.read_critic(state)) > 1e-9


def test_train_produces_finite_returns():
    trainer = _make_trainer()
    trainer.train()
    returns = trainer.recorder.trajectory(ProgressMeasureEnum.RETURN)
    assert all(r == r for r in returns)  # no NaNs
    assert all(abs(r) < 1e6 for r in returns)  # no blow-up/divergence
