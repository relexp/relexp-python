"""Exponential/logarithmic decay schedule fit from (start, end, duration).

Java reference: core.foundation.gadget.math.LogarithmicDecay
(C:\\JavaCode\\relexp-java\\src\\main\\java\\core\\foundation\\gadget\\math\\LogarithmicDecay.java)

https://en.wikipedia.org/wiki/Exponential_decay

    out(t) = e^C * e^(-gamma*t)

``C`` and ``gamma`` are fit so that ``out(0) == out_start`` and
``out(time_end) == out_end``:

    C = ln(out_start)
    gamma = -ln(max(SMALL, out_end) / out_start) / time_end

Reused by chapters 5, 6, 8, 10, 12 in addition to chapter 3, where
``LogarithmicDecay(0.01, 0.01, nFits)`` (start == end) makes the schedule
degenerate to a constant 0.01 -- this is intentional chapter-3 behavior,
not a bug to "fix" here.

Java's ``Preconditions.checkArgument`` failures are translated as
``ValueError``, consistent with the rest of this codebase.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

SMALL = 1e-20


@dataclass
class LogarithmicDecay:
    out_start: float
    out_end: float
    time_end: float
    _c: float = field(init=False, repr=False)
    _gamma: float = field(init=False, repr=False)

    def __post_init__(self) -> None:
        if not self.time_end > 0:
            raise ValueError("End time must be positive")
        self._c = math.log(self.out_start)
        minus_gamma_time = math.log(max(SMALL, self.out_end) / math.exp(self._c))
        self._gamma = -minus_gamma_time / self.time_end

    @staticmethod
    def of(out_start: float, out_end: float, time_end: float) -> "LogarithmicDecay":
        return LogarithmicDecay(out_start, out_end, time_end)

    def calc_out(self, time: float) -> float:
        if not time >= 0:
            raise ValueError("Time must be positive")
        if not time <= self.time_end:
            raise ValueError("Time must be less than timeEnd")
        return math.exp(self._c) * math.exp(-self._gamma * time)
