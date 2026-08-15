"""Builds the 400-kernel (20x20) RBF grid and matching training/grid data
used by ``RunnerRadialBasis3dFunction``'s 2D fit, over x in [-3, 3] and
y in [0, 7]. Each axis's kernel sigma scales with inter-kernel spacing
(``K_SIGMA * range / (n_kernels - 1)``), not a hand-picked constant.
"""
from __future__ import annotations

from typing import Callable

from src.core.gadget.training.train_data import TrainData
from src.core.nextlevelrl.radial_basis.kernel import Kernel
from src.core.nextlevelrl.radial_basis.kernels import Kernels

LENGTH = 50
N_KERNELS_EACH_DIM = 20
K_SIGMA = 0.5
X_MIN, X_MAX = -3.0, 3.0
Y_MIN, Y_MAX = 0.0, 7.0


def get_x_data() -> list[float]:
    return _linspace(X_MIN, X_MAX, LENGTH)


def get_y_data() -> list[float]:
    return _linspace(Y_MIN, Y_MAX, LENGTH)


def create_kernels() -> Kernels:
    kernels = Kernels.empty()
    sigma_x = K_SIGMA * ((X_MAX - X_MIN) / (N_KERNELS_EACH_DIM - 1))
    sigma_y = K_SIGMA * ((Y_MAX - Y_MIN) / (N_KERNELS_EACH_DIM - 1))
    x_list = _linspace(X_MIN, X_MAX, N_KERNELS_EACH_DIM)
    y_list = _linspace(Y_MIN, Y_MAX, N_KERNELS_EACH_DIM)
    for x in x_list:
        for y in y_list:
            kernels.add_kernel(Kernel.of_sigmas([x, y], [sigma_x, sigma_y]))
    return kernels


def create_train_data(fn: Callable[[float, float], float]) -> TrainData:
    data = TrainData.empty()
    for x in get_x_data():
        for y in get_y_data():
            data.add_list_in([x, y], fn(x, y))
    return data


def create_array_data(fn: Callable[[float, float], float]) -> list[list[float]]:
    xs = get_x_data()
    ys = get_y_data()
    grid = [[0.0] * LENGTH for _ in range(LENGTH)]
    for xi, x in enumerate(xs):
        for yi, y in enumerate(ys):
            grid[yi][xi] = fn(x, y)
    return grid


def _linspace(start: float, end: float, n: int) -> list[float]:
    if n == 1:
        return [start]
    step = (end - start) / (n - 1)
    return [start + i * step for i in range(n)]
