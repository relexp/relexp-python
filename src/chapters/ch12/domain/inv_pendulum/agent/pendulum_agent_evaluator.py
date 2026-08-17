"""Runs the agent GREEDILY (no exploration) from a start state and records
one ``MeasuresPendulumSimulation`` per step until it fails or runs out of
time. The recorded (state, action) pair for step *i* is the PRE-step
state and the action taken from it (recorded before advancing to the new
state), so the first recorded point is at ``time=0``.
"""
from __future__ import annotations

from dataclasses import dataclass, field

from src.chapters.ch12.plotting.measures_pendulum_simulation import MeasuresPendulumSimulation
from src.chapters.ch12.plotting.recorder_pendulum_measure import RecorderPendulumMeasure
from src.core.gadget.cond.counter import Counter

N_STEPS_BETWEEN_RECORDING = 1


@dataclass
class PendulumAgentEvaluator:
    dependencies: object
    recorder: RecorderPendulumMeasure = field(default_factory=RecorderPendulumMeasure.empty)

    @staticmethod
    def of(dependencies) -> "PendulumAgentEvaluator":
        return PendulumAgentEvaluator(dependencies, RecorderPendulumMeasure.empty())

    def evaluate(self, time_max: float, start_state_supplier) -> bool:
        env = self.dependencies.environment
        state = start_state_supplier.get_start_state()
        agent = self.dependencies.agent
        pend_par = env.parameters
        counter = Counter.of_max_count(int(time_max / pend_par.dt))
        is_fail = False
        while counter.is_not_exceeded() and not is_fail:
            action = agent.choose_action_no_exploration(state)
            sr = env.step(state, action)
            measures = MeasuresPendulumSimulation.of(state, action, pend_par)
            state = sr.state_new
            if counter.count % N_STEPS_BETWEEN_RECORDING == 0:
                self.recorder.add(measures)
            is_fail = sr.is_fail
            counter.increase()
        return is_fail
