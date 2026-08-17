"""Experience replay buffer.

``sample_mini_batch()`` samples WITH REPLACEMENT (duplicates within one
mini-batch are possible). ``maybe_delete_old_experience()`` evicts exactly
ONE uniformly-random element (not FIFO, despite the name) once the buffer
is STRICTLY over capacity (``is_full() = size() > max``, so the buffer is
allowed to reach exactly ``max_size_replay_buffer`` before the first
eviction). ``MiniBatch`` collapses to a plain ``list[ExperiencePendulum]``
(no added value over Java's thin ``Iterable`` wrapper, matching the same
simplification already applied to ``MultiStepResults`` in chapters 6/11).
"""
from __future__ import annotations

import random
from dataclasses import dataclass, field

from src.chapters.ch12.domain.inv_pendulum.trainer.experience_pendulum import ExperiencePendulum
from src.chapters.ch12.domain.inv_pendulum.trainer.trainer_parameters_pendulum import TrainerParameters


@dataclass
class ReplayBuffer:
    trainer_parameters: TrainerParameters
    buffer: list[ExperiencePendulum] = field(default_factory=list)

    @staticmethod
    def of(dependencies) -> "ReplayBuffer":
        return ReplayBuffer(dependencies.trainer_parameters, [])

    def size(self) -> int:
        return len(self.buffer)

    def sample_mini_batch(self) -> list[ExperiencePendulum]:
        min_size = min(len(self.buffer), self.trainer_parameters.size_mini_batch)
        return [self.buffer[self._random_index()] for _ in range(min_size)]

    def add(self, e: ExperiencePendulum) -> None:
        self.buffer.append(e)

    def maybe_delete_old_experience(self) -> None:
        if self.is_full():
            del self.buffer[self._random_index()]

    def is_full(self) -> bool:
        return len(self.buffer) > self.trainer_parameters.max_size_replay_buffer

    def _random_index(self) -> int:
        return random.randrange(len(self.buffer))
