"""Trains the tiny neural contextual bandit (a one-layer linear Q-value
network) and plots filtered error-band charts of loss and the two arms'
learned Q-values.

Run via: python -m run.ch12.runner_bandit_value_trainer
"""
from __future__ import annotations

import time

import matplotlib.pyplot as plt

from src.chapters.ch10.factory.factory_environment_parameters_bandit import very_high_left_probability
from src.chapters.ch12.domain.bandit.trainer.bandit_action_value_trainer import BanditActionValueTrainer
from src.chapters.ch12.domain.bandit.trainer.bandit_trainer_parameters import BanditTrainerParameters
from src.chapters.ch12.factory import bandit_trainer_dependencies_factory
from src.chapters.ch12.plotting.error_band_plotter_bandit_neural import plot_error_band_bandit_neural
from src.chapters.ch12.plotting.measures_bandit_neural_enum import MeasuresBanditNeuralEnum

N_EPOCHS = 2_000
LEARNING_RATE = 0.01
BATCH_SIZE = 1
N_EPOCHS_BETWEEN_LOGGING = 500
N_WINDOWS_FILTERING = 10


def main(
        n_epochs: int = N_EPOCHS,
        learning_rate: float = LEARNING_RATE,
        batch_size: int = BATCH_SIZE,
        n_windows_filtering: int = N_WINDOWS_FILTERING,
        show: bool = True,
):
    env_params = very_high_left_probability()
    trainer_params = BanditTrainerParameters(
        n_epochs=n_epochs, learning_rate=learning_rate, batch_size=batch_size,
        n_epochs_between_logging=N_EPOCHS_BETWEEN_LOGGING)
    dependencies = bandit_trainer_dependencies_factory.produce(env_params, trainer_params)

    trainer = BanditActionValueTrainer.create(dependencies)
    start = time.perf_counter()
    trainer.train()
    print(f"Time: {time.perf_counter() - start:.2f} s")

    axes = [
        plot_error_band_bandit_neural(trainer.recorder, measure, n_windows=n_windows_filtering)
        for measure in (MeasuresBanditNeuralEnum.LOSS, MeasuresBanditNeuralEnum.VALUE_LEFT,
                         MeasuresBanditNeuralEnum.VALUE_RIGHT)
    ]

    if show:
        plt.show()

    return trainer, axes


if __name__ == "__main__":
    main()
