"""Test-fixture builder: fills an ``AgentMemory`` with a synthetic,
deterministic value for every ``(action, fee, occupancy)`` triple -- NOT
real learned values, only used to build predictable mocked memories for
tests. Note the inclusive ``0..n_spots`` occupancy range here, which is
deliberately wider than the heat-map/curve plotters' exclusive
``0..n_spots-1`` range (see ch8-analysis.md section 2).
"""
from __future__ import annotations

from src.chapters.ch8.domain.agent.agent_memory import AgentMemory
from src.chapters.ch8.domain.agent.state_action_parking import StateActionParking
from src.chapters.ch8.domain.environment.action_parking import ActionParking
from src.chapters.ch8.domain.environment.fee_enum import FeeEnum
from src.chapters.ch8.domain.environment.parking_parameters import ParkingParameters
from src.chapters.ch8.domain.environment.state_parking import StateParking
from src.chapters.ch8.factory import agent_parking_parameters_factory
from src.core.gadget.cond.counter import Counter


def fill_memory(parameters: ParkingParameters, counter: Counter, am: AgentMemory) -> None:
    for a in ActionParking.all_actions():
        for f in FeeEnum.all_fees():
            for n_occ in range(parameters.n_spots + 1):
                s = StateParking.of_start(n_occ, f)
                sa = StateActionParking.of(s, a)
                am.write(sa, get_mocked_value(s, a, parameters))
                counter.increase()


def get_mocked_value(state_random: StateParking, a: ActionParking, parameters: ParkingParameters) -> float:
    return state_random.fee.fee_value(parameters) * state_random.n_occupied + a.ordinal


def create_mock(parameters: ParkingParameters) -> AgentMemory:
    agent_parameters = agent_parking_parameters_factory.for_test()
    memory = AgentMemory.of(agent_parameters)
    fill_memory(parameters, Counter(), memory)
    return memory
