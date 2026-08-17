"""Hyperparameters for ``BanditActionValueTrainer``."""
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class BanditTrainerParameters:
    n_epochs: int
    learning_rate: float
    batch_size: int
    n_epochs_between_logging: int
