"""Turns a list of ``Experience`` into a ``TrainData`` for fitting the
long memory: input = the reduced OLD state, output = a 1-step TD target
bootstrapped off the long memory's CURRENT read of the reduced NEW state
(terminal transitions use the reward alone, with no bootstrap term).
"""
from __future__ import annotations

from typing import List

from src.chapters.ch14.domain.environment.experience import Experience
from src.chapters.ch14.domain.settings.trainer_settings import TrainerSettings
from src.chapters.ch14.implem.pong.pong_settings import PongSettings
from src.chapters.ch14.implem.pong_memory.ball_hit_floor_calculator import BallHitFloorCalculator
from src.chapters.ch14.implem.pong_memory.state_adapter_pong import as_input, state_long
from src.core.gadget.training.train_data import TrainData


class MiniBatchAdapterPong:
    def __init__(self, settings: PongSettings, environment, long_memory, trainer_settings: TrainerSettings):
        self.settings = settings
        self.environment = environment
        self.long_memory = long_memory
        self.trainer_settings = trainer_settings

    @staticmethod
    def of(settings: PongSettings, environment, long_memory, trainer_settings: TrainerSettings) -> "MiniBatchAdapterPong":
        return MiniBatchAdapterPong(settings, environment, long_memory, trainer_settings)

    def adapt(self, experiences: List[Experience]) -> TrainData:
        time_hit_calculator = BallHitFloorCalculator.of(self.environment, self.settings)
        buffer = TrainData.empty()
        for exp in experiences:
            sl = state_long(time_hit_calculator, exp.state)
            sl_new = state_long(time_hit_calculator, exp.state_new)
            value = (
                exp.reward if exp.is_terminal
                else exp.reward + self.trainer_settings.gamma * self.long_memory.read(sl_new)
            )
            buffer.add_list_in(as_input(sl), value)
        return buffer
