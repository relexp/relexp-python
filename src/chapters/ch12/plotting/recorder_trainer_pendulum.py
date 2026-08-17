"""Accumulates one ``MeasuresPendulumTraining`` snapshot per training
episode and maps the recorded history into per-measure trajectories for
plotting.
"""
from __future__ import annotations

from dataclasses import dataclass, field

from src.chapters.ch12.domain.inv_pendulum.environment.state_pendulum import StatePendulum
from src.chapters.ch12.plotting.measure_pendulum_enum import MeasurePendulumEnum
from src.chapters.ch12.plotting.measures_pendulum_training import MeasuresPendulumTraining


@dataclass
class RecorderTrainerPendulum:
    measures: list[MeasuresPendulumTraining] = field(default_factory=list)

    @staticmethod
    def empty() -> "RecorderTrainerPendulum":
        return RecorderTrainerPendulum()

    def add(self, measures: MeasuresPendulumTraining) -> None:
        self.measures.append(measures)

    def is_empty(self) -> bool:
        return len(self.measures) == 0

    def trajectory(self, measure: MeasurePendulumEnum) -> list[float]:
        return [measure.map_function(m) for m in self.measures]

    def add_record(self, ei: float, sum_rewards: float, s: StatePendulum, dependencies) -> None:
        agent = dependencies.agent
        state0 = StatePendulum.of_start(0.0, 0.0)
        av_list = agent.read(state0)
        measures = MeasuresPendulumTraining(
            episode=ei,
            sum_rewards=sum_rewards,
            time=s.n_steps * dependencies.environment.parameters.dt,
            n_steps=s.n_steps,
            loss=agent.loss(),
            q0ccw=av_list[0].action_value,
            q0n=av_list[1].action_value,
            q0cw=av_list[2].action_value,
        )
        self.add(measures)
