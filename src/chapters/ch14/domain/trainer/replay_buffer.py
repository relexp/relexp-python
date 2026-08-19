"""Experience replay buffer. Differs from BOTH the already-ported
``TrainData.create_batch`` (unique indices, no replacement) and chapter
12's ``ReplayBuffer`` (``is_full() = size() > max``, strictly
greater-than):

* ``sample_mini_batch()`` samples ``min(size(), size_mini_batch)`` items
  WITH REPLACEMENT -- each draw is an independent random index, so the
  same element can appear more than once in one mini-batch.
* ``is_full()`` is ``size() >= max_size_replay_buffer`` -- GREATER-THAN-
  OR-EQUAL (confirmed against the Java source), the OPPOSITE convention
  from chapter 12's buffer.
* ``maybe_delete_old_experience()`` removes exactly ONE uniformly-random
  element (despite the "old" in the name, eviction is NOT FIFO).
"""
from __future__ import annotations

import random
from dataclasses import dataclass, field
from typing import List


@dataclass
class ReplayBuffer:
    trainer_settings: object
    buffer: List = field(default_factory=list)

    @staticmethod
    def of(trainer_settings) -> "ReplayBuffer":
        return ReplayBuffer(trainer_settings, [])

    def size(self) -> int:
        return len(self.buffer)

    def sample_mini_batch(self) -> List:
        min_size = min(len(self.buffer), self.trainer_settings.size_mini_batch)
        return [self.buffer[self._random_index()] for _ in range(min_size)]

    def add(self, e) -> None:
        self.buffer.append(e)

    def maybe_delete_old_experience(self) -> None:
        if self.is_full():
            del self.buffer[self._random_index()]

    def is_full(self) -> bool:
        return len(self.buffer) >= self.trainer_settings.max_size_replay_buffer

    def _random_index(self) -> int:
        return random.randrange(len(self.buffer))
