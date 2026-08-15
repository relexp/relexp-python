"""Fits a 400-kernel (20x20) RBF network to a 2D sinusoidal target
function and renders reference vs. learned heat maps side by side over
the same x in [-3, 3], y in [0, 7] grid.

Run via: python -m run.ch9.runner_radial_basis_3d_function
"""
from __future__ import annotations

import math

import matplotlib.pyplot as plt

from src.chapters.ch9.factory import radial_3d_factory as factory
from src.core.nextlevelrl.radial_basis.rbf_network import RbfNetwork

F_MAX = 10.0
LEARNING_RATE = 0.9
N_DIM = 2


def _target_fn(x: float, y: float) -> float:
    return F_MAX * math.sin((math.pi / 3) * x * (7 - y))


def main(n_fits: int = 50, show: bool = True):
    kernels = factory.create_kernels()
    rbfn = RbfNetwork.of(kernels, LEARNING_RATE, N_DIM)
    train_data = factory.create_train_data(_target_fn)
    rbfn.fit(train_data, n_fits)

    reference_grid = factory.create_array_data(_target_fn)
    rbf_grid = factory.create_array_data(lambda x, y: rbfn.out_put([x, y]))

    reference_ax = _plot_heat_map(reference_grid, "Reference HeatMap")
    rbf_ax = _plot_heat_map(rbf_grid, "RBF HeatMap")

    if show:
        plt.show()

    return rbfn, [reference_ax, rbf_ax]


def _plot_heat_map(grid: list[list[float]], title: str) -> plt.Axes:
    _, ax = plt.subplots()
    xs = factory.get_x_data()
    ys = factory.get_y_data()
    mesh = ax.pcolormesh(xs, ys, grid, shading="auto")
    ax.set_title(title)
    plt.colorbar(mesh, ax=ax)
    return ax


if __name__ == "__main__":
    main()
