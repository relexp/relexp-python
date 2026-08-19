"""Settings for the RBF long memory: learning rate, kernel-grid
resolution, kernel spread (as a fraction of each axis's range), and epochs
per fit call.

``batch_size`` is dropped (Java's field is declared but never read
anywhere in the shipped chapter -- see ch14-conversion-notes.md).
"""
from __future__ import annotations

from dataclasses import dataclass

from src.chapters.ch14.implem.pong.pong_settings import PongSettings


@dataclass(frozen=True)
class MemorySettings:
    learning_rate: float
    n_kernels_per_dimension: int
    rel_sigma: float
    n_epochs: int

    def get_sigma_time_hit(self, es: PongSettings) -> float:
        return self.rel_sigma * (es.time_max_hit_bottom() - es.time_min_hit_bottom()) / (self.n_kernels_per_dimension - 1)

    def get_sigma_delta_x(self, es: PongSettings) -> float:
        # NOTE: Java's MemorySettings.getSigmaDeltaX uses (yMax - yMin), not
        # (xMax - xMin), for the deltaX-axis sigma -- preserved verbatim.
        # Numerically inert under the shipped FactoryPongSettings, since
        # xMax == yMax == 1 there, but flagged here (and in
        # ch14-conversion-notes.md) in case settings ever diverge.
        return self.rel_sigma * (es.y_max() - es.y_min()) / (self.n_kernels_per_dimension - 1)
