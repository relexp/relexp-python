"""A collection of RBF kernels: computes per-kernel activations for a
single input, then sum-normalizes across kernels so total influence stays
bounded even when few kernels are active (e.g. near state-space edges).

Normalization uses a two-branch epsilon guard for a near-zero activation
sum: below EPS the denominator is ``sum + EPS`` (a slightly different
scaling than the plain ``sum`` branch, not a naive ``sum + eps`` applied
unconditionally) -- this avoids exact division by zero for inputs far
from every kernel center.
"""
from __future__ import annotations

from dataclasses import dataclass, field

from src.core.nextlevelrl.radial_basis.kernel import Kernel

EPS = 1e-6


@dataclass
class Kernels:
    kernels: list[Kernel] = field(default_factory=list)

    @staticmethod
    def empty() -> "Kernels":
        return Kernels([])

    def size(self) -> int:
        return len(self.kernels)

    def add_kernel(self, kernel: Kernel) -> None:
        self.kernels.append(kernel)

    def add_kernels_with_centers_and_sigmas(self, centers: list[float], sigmas: list[float]) -> None:
        for center, sigma in zip(centers, sigmas):
            self.add_kernel(Kernel.of_sigmas([center], [sigma]))

    def get(self, index: int) -> Kernel:
        if not (0 <= index < self.size()):
            raise IndexError(f"kernel index should be between 0 and {self.size() - 1}")
        return self.kernels[index]

    def get_activation_of_single_input_no_normalize(self, input_: list[float]) -> list[float]:
        return self._get_activation_of_single_input(input_, normalize=False)

    def get_activation_of_single_input(self, input_: list[float]) -> list[float]:
        return self._get_activation_of_single_input(input_, normalize=True)

    def _get_activation_of_single_input(self, input_: list[float], normalize: bool) -> list[float]:
        if self.size() == 0:
            raise ValueError("kernels should not be empty")
        if len(input_) != self.kernels[0].n_dimensions():
            raise ValueError("input size should be same as kernels dimensions")
        activations = [kernel.activation(input_) for kernel in self.kernels]
        return self._normalize(activations, sum(activations)) if normalize else activations

    @staticmethod
    def _normalize(activations: list[float], total: float) -> list[float]:
        denominator = (total + EPS) if total < EPS else total
        return [a / denominator for a in activations]
