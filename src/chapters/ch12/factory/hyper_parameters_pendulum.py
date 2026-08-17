"""Top-level runner knobs for the pendulum DQN trainer, plus the three
presets used by the runners.

``FAIL_PEN_START_RANDOM`` is the preset actually used by
``run/ch12/runner_pendulum_trainer.py`` (mirroring
``RunnerPendulumTrainer``/``RunnerPendulumAnimation`` in Java).
"""
from __future__ import annotations

import dataclasses
from dataclasses import dataclass

N_EPISODES = 250
LEARNING_RATE0 = 0.01
LEARNING_RATE1 = 0.001
SIZE_MINI_BATCH = 32
N_HIDDEN_UNITS = 32
N_HIDDEN_LAYERS = 0


@dataclass(frozen=True)
class HyperParametersPendulum:
    n_hidden_layers: int
    n_hidden_units: int
    is_fail_penalty: bool
    is_random_start: bool
    n_episodes: int
    learning_rate_start_end: tuple[float, float]
    size_mini_batch: int


FAIL_PEN_START_UPRIGHT = HyperParametersPendulum(
    n_hidden_layers=N_HIDDEN_LAYERS,
    n_hidden_units=N_HIDDEN_UNITS,
    is_fail_penalty=True,
    is_random_start=False,
    n_episodes=N_EPISODES,
    learning_rate_start_end=(LEARNING_RATE0, LEARNING_RATE1),
    size_mini_batch=SIZE_MINI_BATCH,
)

CLOSE_TO_REF_START_UPRIGHT = HyperParametersPendulum(
    n_hidden_layers=N_HIDDEN_LAYERS,
    n_hidden_units=N_HIDDEN_UNITS,
    is_fail_penalty=False,
    is_random_start=False,
    n_episodes=N_EPISODES,
    learning_rate_start_end=(LEARNING_RATE0, LEARNING_RATE1),
    size_mini_batch=SIZE_MINI_BATCH,
)

FAIL_PEN_START_RANDOM = dataclasses.replace(FAIL_PEN_START_UPRIGHT, is_random_start=True)
