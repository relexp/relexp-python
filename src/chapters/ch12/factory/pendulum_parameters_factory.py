"""Preset ``PendulumParameters`` bundles."""
from __future__ import annotations

import dataclasses
import math

from src.chapters.ch12.domain.inv_pendulum.environment.pendulum_parameters import PendulumParameters


def create_for_test() -> PendulumParameters:
    return PendulumParameters(
        inertia=0.33,
        length=1.0,
        m=1.0,
        dt=0.01,
        g=9.81,
        reward_fail=-100.0,
        reward_step=0.0,
        angle_max=math.pi / 4,
        angle_speed_max=3.0,
        lambda_en_loss=1.0,
        lambda_fail=1.0,
        max_time=5.0,
    )


def create_for_trainer_test() -> PendulumParameters:
    return dataclasses.replace(
        create_for_test(),
        dt=0.1,
        max_time=10.0,
        angle_max=math.pi / 4,
        lambda_en_loss=0.0,
        reward_fail=-1.0,
        reward_step=0.0,
    )


def create_for_trainer_running_fail_penalty() -> PendulumParameters:
    return dataclasses.replace(create_for_trainer_test(), lambda_en_loss=0.1)


def create_for_trainer_running_closer_to_ref_reward() -> PendulumParameters:
    return dataclasses.replace(create_for_trainer_running_fail_penalty(), lambda_fail=0.0)
