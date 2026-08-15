"""Clips a batch of TD/regression errors to +/- error_bound and counts how
many were clipped this call (the clip count resets on every ``clip``
call, it is not cumulative across calls). With ``error_bound = inf``
(RbfNetwork's default), this is a no-op that never clips and never
counts -- exercised as inert plumbing by the linear/RBF fitters, but
usable with a finite bound by other consumers reusing this same network.
"""
from __future__ import annotations

from dataclasses import dataclass, field

from src.core.gadget.cond.counter import Counter
from src.core.util.math_util import clip


@dataclass
class TdErrorClipper:
    error_bound: float
    counter: Counter = field(default_factory=Counter.empty)
    _error_list_size: int = 0

    @staticmethod
    def of(error_bound: float) -> "TdErrorClipper":
        return TdErrorClipper(error_bound, Counter.empty(), 0)

    def n_clips(self) -> int:
        return self.counter.count

    def error_list_size(self) -> int:
        return self._error_list_size

    def clip(self, errors: list[float]) -> list[float]:
        self.counter.reset()
        self._error_list_size = len(errors)
        for error in errors:
            if abs(error) > self.error_bound:
                self.counter.increase()
        return [clip(error, -self.error_bound, self.error_bound) for error in errors]
