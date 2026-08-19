"""An always-zero, read-only placeholder long memory: ``read`` always
returns 0, and ``write``/``fit`` always raise (this memory cannot be
trained). Used wherever no trained value signal should be assumed (tests,
and conceptually the "before training" baseline -- though the shipped
runner actually relies on ``LongMemoryRbf``'s freshly-initialized
all-zero weights for that instead, see ch14-conversion-notes.md).
"""
from __future__ import annotations

from typing import Optional

from src.chapters.ch14.implem.pong.state_long_pong import StateLongPong
from src.core.gadget.training.train_data import TrainData


class LongMemoryZero:
    @staticmethod
    def create() -> "LongMemoryZero":
        return LongMemoryZero()

    def read(self, state: StateLongPong) -> float:
        return 0.0

    def write(self, state: StateLongPong, value: float) -> None:
        raise NotImplementedError

    def fit(self, data: TrainData, n_fits: Optional[int] = None) -> None:
        raise NotImplementedError
