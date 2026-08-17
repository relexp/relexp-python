"""No-learning physics/plotting sanity check: a fixed hand-written
bang-bang controller (CCW once the angle exceeds 20% of angle_max, else
no torque) that can only ever slow a positive-angle fall, not a negative
one -- this is a physics/plot demo, not a real controller.

Run via: python -m run.ch12.runner_pendulum_simulation
"""
from __future__ import annotations

import math

import matplotlib.pyplot as plt

from src.chapters.ch12.domain.inv_pendulum.environment.action_pendulum import ActionPendulum
from src.chapters.ch12.domain.inv_pendulum.environment.environment_pendulum import EnvironmentPendulum
from src.chapters.ch12.domain.inv_pendulum.environment.start_state_suppliers import StartStateSupplierEnum
from src.chapters.ch12.factory.pendulum_parameters_factory import create_for_test
from src.chapters.ch12.plotting.measures_pendulum_simulation import MeasuresPendulumSimulation
from src.chapters.ch12.plotting.measures_pendulum_simulation_enum import MeasuresPendulumSimulationEnum
from src.chapters.ch12.plotting.recorder_pendulum_measure import RecorderPendulumMeasure

MAX_ANGLE_FRACTION = 0.2
N_STEPS = 150
N_STEPS_BETWEEN_RECORDING = 10


def main(n_steps: int = N_STEPS, n_steps_between_recording: int = N_STEPS_BETWEEN_RECORDING, show: bool = True):
    parameters = create_for_test()
    environment = EnvironmentPendulum.of(parameters)
    state = StartStateSupplierEnum.SMALL_ANGLE_ZERO_SPEED.create().get_start_state()
    angle_torque_activation = parameters.angle_max * MAX_ANGLE_FRACTION

    recorder = RecorderPendulumMeasure.empty()
    for i in range(n_steps):
        action = ActionPendulum.CCW if state.angle > angle_torque_activation else ActionPendulum.N
        sr = environment.step(state, action)
        measures = MeasuresPendulumSimulation.of(state, action, parameters)
        state = sr.state_new
        if i % n_steps_between_recording == 0:
            recorder.add(measures)

    ax = _plot(angle_torque_activation, recorder)

    if show:
        plt.show()

    return ax


def _plot(angle_torque_activation: float, recorder: RecorderPendulumMeasure):
    _, ax = plt.subplots()
    time_s = recorder.trajectory(MeasuresPendulumSimulationEnum.TIME)
    ax.plot(time_s, recorder.trajectory(MeasuresPendulumSimulationEnum.ANGLE_DEG), label="Theta (deg)")
    ax.plot(time_s, recorder.trajectory(MeasuresPendulumSimulationEnum.ANGULAR_SPEED_DEG),
            label="Theta. spd. (deg/s)")
    ax.plot(time_s, recorder.trajectory(MeasuresPendulumSimulationEnum.ANGLE_MAX_DEG), label="Theta. max (deg)")
    ax.set_xlabel("Time (s)")
    ax.set_title(f"Theta limit (deg) = {math.degrees(angle_torque_activation):.2f}")
    ax.legend()
    return ax


if __name__ == "__main__":
    main()
