"""A single Gaussian radial-basis-function kernel:
``activation(x) = exp(-sum_d(gamma_d * (x_d - center_d)^2))``.

Built either from per-dimension sigmas (``gamma = 1 / (2 * sigma^2)``,
the "spread" of the bump -- larger sigma gives a wider, flatter bump) or
from gammas directly. Uses ``math.exp`` directly rather than a
lookup-table approximation, which is strictly more accurate, not a
behavioral regression.
"""
from __future__ import annotations

import math
from dataclasses import dataclass


@dataclass(frozen=True)
class Kernel:
    center_coordinates: tuple[float, ...]
    gammas: tuple[float, ...]

    @staticmethod
    def of_sigmas(centers: list[float], sigmas: list[float]) -> "Kernel":
        if len(centers) != len(sigmas):
            raise ValueError("centers and sigmas must have same length")
        return Kernel(tuple(centers), tuple(Kernel.gamma(sigma) for sigma in sigmas))

    @staticmethod
    def of_gammas(centers: list[float], gammas: list[float]) -> "Kernel":
        if len(centers) != len(gammas):
            raise ValueError("center_coordinates and gammas should have same length")
        return Kernel(tuple(centers), tuple(gammas))

    def activation(self, input_: list[float]) -> float:
        distance_squared_sum = sum(
            gamma * (x - center) ** 2
            for x, center, gamma in zip(input_, self.center_coordinates, self.gammas)
        )
        return math.exp(-distance_squared_sum)

    @staticmethod
    def gamma(sigma: float) -> float:
        return 1.0 / (2.0 * sigma * sigma)

    def n_dimensions(self) -> int:
        return len(self.center_coordinates)
