"""Synthetic state/target data used only by this chapter's unit tests, not
by any runner. Mirrors Java's ``MockedTrainDataFactory`` 1:1.
"""
from __future__ import annotations

from src.chapters.ch12.domain.inv_pendulum.agent.action_and_its_value import ActionAndItsValue
from src.chapters.ch12.domain.inv_pendulum.environment.action_pendulum import ActionPendulum
from src.chapters.ch12.domain.inv_pendulum.environment.pendulum_parameters import PendulumParameters
from src.chapters.ch12.domain.inv_pendulum.environment.start_state_suppliers import StartStateSupplierEnum

EPSILON = 0.1


def get_list_of_inputs() -> list[list[float]]:
    return [
        [0.01, 0.02],
        [-0.5, 0.1],
        [0.3, 0.2],
        [-1.0, -2.0],
        [0.0, 0.0],
        [1.0, 0.0],
        [-1.0, 0.0],
        [0.001, 0.002],
    ]


def get_action_value_list(list_of_inputs: list[list[float]]) -> list[ActionAndItsValue]:
    av_list = []
    for angle, ang_spd in list_of_inputs:
        if abs(angle) < EPSILON and abs(ang_spd) < EPSILON:
            av_list.append(ActionAndItsValue.of(ActionPendulum.N, 10.0))
        elif angle < 0:
            av_list.append(ActionAndItsValue.of(ActionPendulum.CW, 10.0))
        elif angle > 0:
            av_list.append(ActionAndItsValue.of(ActionPendulum.CCW, 10.0))
    return av_list


def get_action_value_list_neg_values(list_of_inputs: list[list[float]]) -> list[ActionAndItsValue]:
    av_list = []
    for angle, ang_spd in list_of_inputs:
        if abs(angle) < EPSILON and abs(ang_spd) < EPSILON:
            av_list.append(ActionAndItsValue.of(ActionPendulum.N, 0.0))
        elif angle < 0:
            av_list.append(ActionAndItsValue.of(ActionPendulum.CCW, -10.0))
        elif angle > 0:
            av_list.append(ActionAndItsValue.of(ActionPendulum.CW, -10.0))
    return av_list


def get_list_of_random_inputs(n_inputs: int, pp: PendulumParameters) -> list[list[float]]:
    start_state_supplier = StartStateSupplierEnum.RANDOM_FEASIBLE_ANGLE_AND_SPEED.of(pp)
    return [start_state_supplier.get_start_state().as_list() for _ in range(n_inputs)]


def get_action_value_list_with_value(
        list_of_inputs: list[list[float]], action_value: float,
) -> list[ActionAndItsValue]:
    return [ActionAndItsValue.of(ActionPendulum.random(), action_value) for _ in list_of_inputs]
