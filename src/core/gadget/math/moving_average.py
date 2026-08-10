"""Fixed-length sliding-window average, used to smooth error/fitting curves for plotting.

The window grows until it reaches ``length_window``, then slides (oldest
value evicted on each further ``add_value``). ``average()`` of an empty
window is ``0.0``, not a division-by-zero error.
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field


@dataclass
class MovingAverage:
    length_window: int
    in_list: list[float]
    _deque: deque[float] = field(init=False, repr=False)

    def __post_init__(self) -> None:
        self._deque = deque()

    def get_filtered(self) -> list[float]:
        return [self.add_value(value) for value in self.in_list]

    def add_value(self, value: float) -> float:
        if self.filled():
            self._deque.popleft()
        self._deque.append(value)
        return self.average()

    def average(self) -> float:
        return 0.0 if not self._deque else sum(self._deque) / len(self._deque)

    def filled(self) -> bool:
        return len(self._deque) == self.length_window
