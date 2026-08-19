"""Adapts ``StateAdapterPong.state_long`` to the state-interpreter shape
``ActionSequenceRoller`` expects (``interpret(state) -> reduced state``),
used to query the long memory's bootstrap value during rollouts.
"""
from __future__ import annotations

from src.chapters.ch14.implem.pong.state_long_pong import StateLongPong
from src.chapters.ch14.implem.pong.state_pong import StatePong
from src.chapters.ch14.implem.pong_memory.ball_hit_floor_calculator import BallHitFloorCalculator
from src.chapters.ch14.implem.pong_memory.state_adapter_pong import state_long


class StateInterpreterPong:
    def __init__(self, time_hit_calculator: BallHitFloorCalculator):
        self.time_hit_calculator = time_hit_calculator

    @staticmethod
    def create(time_hit_calculator: BallHitFloorCalculator) -> "StateInterpreterPong":
        return StateInterpreterPong(time_hit_calculator)

    def interpret(self, state_pong: StatePong) -> StateLongPong:
        return state_long(self.time_hit_calculator, state_pong)
