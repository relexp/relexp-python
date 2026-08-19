"""Assembles the full ``TrainerDependencies`` bundle.

``for_test(trainer_settings)`` always uses ``.for_test()``-level planning
and memory settings regardless of which ``trainer_settings`` is passed --
preserved from Java exactly, several tests rely on this fixed combination.

``for_running(trainer_settings=None)`` mirrors Java's parameterless
``FactoryDependencies.forRunning()`` (defaulting to
``factory_trainer_settings.for_running()``), but additionally accepts an
explicit ``trainer_settings`` override. This is a small, deliberate
addition beyond the Java source -- needed because a runner smoke test
(``run/ch14/runner_shallow_planner_fitted_memory.py``) must exercise the
SAME ``.for_running()``-level planning/memory settings at a drastically
reduced training workload; Java has no equivalent facility since it has
no automated smoke test for this runner.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

from src.chapters.ch14.domain.settings.memory_settings import MemorySettings
from src.chapters.ch14.domain.settings.planning_settings import PlanningSettings
from src.chapters.ch14.domain.settings.trainer_settings import TrainerSettings
from src.chapters.ch14.domain.trainer.replay_buffer import ReplayBuffer
from src.chapters.ch14.domain.trainer.trainer_dependencies import TrainerDependencies
from src.chapters.ch14.factory import (
    factory_memory_settings,
    factory_planner,
    factory_planning_settings,
    factory_pong_settings,
    factory_state_pong,
    factory_trainer_settings,
)
from src.chapters.ch14.implem.pong.environment_pong import EnvironmentPong
from src.chapters.ch14.implem.pong.pong_settings import PongSettings
from src.chapters.ch14.implem.pong_memory.ball_hit_floor_calculator import BallHitFloorCalculator
from src.chapters.ch14.implem.pong_memory.long_memory_rbf import LongMemoryRbf
from src.chapters.ch14.implem.pong_memory.mini_batch_adapter_pong import MiniBatchAdapterPong
from src.core.gadget.cond.counter import Counter
from src.core.gadget.timer.cpu_timer import CpuTimer


@dataclass
class _Settings:
    trainer_settings: TrainerSettings
    env_settings: PongSettings
    planning_settings: PlanningSettings
    memory_settings: MemorySettings


def for_test(trainer_settings: TrainerSettings) -> TrainerDependencies:
    settings = _Settings(
        trainer_settings=trainer_settings,
        env_settings=factory_pong_settings.create(),
        planning_settings=factory_planning_settings.for_test(),
        memory_settings=factory_memory_settings.for_test(),
    )
    return _produce(settings)


def for_running(trainer_settings: Optional[TrainerSettings] = None) -> TrainerDependencies:
    settings = _Settings(
        trainer_settings=trainer_settings or factory_trainer_settings.for_running(),
        env_settings=factory_pong_settings.create(),
        planning_settings=factory_planning_settings.for_running(),
        memory_settings=factory_memory_settings.for_running(),
    )
    return _produce(settings)


def _produce(settings: _Settings) -> TrainerDependencies:
    state_factory = factory_state_pong.FactoryStatePong.of(settings.env_settings)
    environment = EnvironmentPong.of(settings.env_settings)
    calculator = BallHitFloorCalculator.of(environment, settings.env_settings)
    planner = factory_planner.of(settings.planning_settings, calculator, settings.trainer_settings)
    memory = LongMemoryRbf.of(settings.memory_settings, settings.env_settings)
    adapter = MiniBatchAdapterPong.of(settings.env_settings, environment, memory, settings.trainer_settings)

    return TrainerDependencies(
        trainer_settings=settings.trainer_settings,
        env_settings=settings.env_settings,
        environment=environment,
        state_supplier=state_factory.random,
        planner=planner,
        long_memory=memory,
        replay_buffer=ReplayBuffer.of(settings.trainer_settings),
        mini_batch_adapter=adapter,
        time_to_hit_calculator=calculator,
        step_counter=Counter.of_max_count(settings.trainer_settings.max_steps_per_episode),
        epis_counter=Counter.of_max_count(settings.trainer_settings.max_episodes),
        timer=CpuTimer.empty(),
    )
