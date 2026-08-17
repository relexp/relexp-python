"""Preset ``BanditTrainerParameters`` bundle used by the bandit runner."""
from __future__ import annotations

from src.chapters.ch12.domain.bandit.trainer.bandit_trainer_parameters import BanditTrainerParameters


def produce() -> BanditTrainerParameters:
    return BanditTrainerParameters(n_epochs=2_000, learning_rate=0.01, batch_size=1, n_epochs_between_logging=500)
