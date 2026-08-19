"""Assembles a ``Planner`` from planning settings, a shared
``BallHitFloorCalculator``, and trainer settings (needed only for
``gamma``). Every call constructs its OWN fresh ``EnvironmentPong``
internally -- harmless since ``EnvironmentPong`` is a stateless function
of ``PongSettings``.
"""
from __future__ import annotations

from src.chapters.ch14.domain.planner.action_sequence_roller import ActionSequenceRoller
from src.chapters.ch14.domain.planner.planner import Planner
from src.chapters.ch14.domain.settings.planning_settings import PlanningSettings
from src.chapters.ch14.domain.settings.trainer_settings import TrainerSettings
from src.chapters.ch14.factory import factory_planning_settings, factory_pong_settings
from src.chapters.ch14.implem.pong.action_selector_pong import ActionSelectorPong
from src.chapters.ch14.implem.pong.environment_pong import EnvironmentPong
from src.chapters.ch14.implem.pong_memory.ball_hit_floor_calculator import BallHitFloorCalculator
from src.chapters.ch14.implem.pong_memory.state_interpreter_pong import StateInterpreterPong


def for_test(calculator: BallHitFloorCalculator, trainer_settings: TrainerSettings) -> Planner:
    return of(factory_planning_settings.for_test(), calculator, trainer_settings)


def for_executor(max_depth: int, calculator: BallHitFloorCalculator, trainer_settings: TrainerSettings) -> Planner:
    return of(factory_planning_settings.for_executor(max_depth), calculator, trainer_settings)


def of(planning_settings: PlanningSettings, calculator: BallHitFloorCalculator, trainer_settings: TrainerSettings) -> Planner:
    env_settings = factory_pong_settings.create()
    environment = EnvironmentPong.of(env_settings)
    interpreter = StateInterpreterPong.create(calculator)
    action_sequence_roller = ActionSequenceRoller.of(environment, interpreter, trainer_settings)
    action_selector = ActionSelectorPong.of(planning_settings.prob_action_change)
    return Planner.create(action_selector, action_sequence_roller, planning_settings)
