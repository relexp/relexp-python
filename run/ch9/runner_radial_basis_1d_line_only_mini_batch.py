"""Fits a 6-kernel RBF network to a straight-line 10-point data set
(y = x scaled to [0, 10]) via ``RbfNetwork.fit`` -- "mini batch" in the
name refers to the training set itself being small (10 points), not to
any sub-sampling inside ``fit``, which always uses the entire supplied
data on every fit. Plots the fitted correlation curve and the learned
weight at each kernel center.

Run via: python -m run.ch9.runner_radial_basis_1d_line_only_mini_batch
"""
from __future__ import annotations

import matplotlib.pyplot as plt

from src.core.gadget.training.train_data import TrainData
from src.core.nextlevelrl.radial_basis.kernels import Kernels
from src.core.nextlevelrl.radial_basis.rbf_network import RbfNetwork

MAX_X = 10.0
MAX_Y = 10.0
N_KERNELS = 6
SIGMA = 0.5 * (MAX_X / (N_KERNELS - 1))
LEARNING_RATE = 0.1
N_ITEMS_PLOTTING = 100
BATCH_SIZE = 10
N_DIM = 1


def _linspace(start: float, end: float, n: int) -> list[float]:
    if n == 1:
        return [start]
    step = (end - start) / (n - 1)
    return [start + i * step for i in range(n)]


def _build_network() -> RbfNetwork:
    centers = _linspace(0.0, MAX_X, N_KERNELS)
    kernels = Kernels.empty()
    kernels.add_kernels_with_centers_and_sigmas(centers, [SIGMA] * N_KERNELS)
    return RbfNetwork.of(kernels, LEARNING_RATE, N_DIM)


def _training_data() -> TrainData:
    in_training = _linspace(0.0, MAX_X, BATCH_SIZE)
    out_training = _linspace(0.0, MAX_Y, BATCH_SIZE)
    data = TrainData.empty()
    for x, y in zip(in_training, out_training):
        data.add_list_in([x], y)
    return data


def main(n_fits: int = 1000, show: bool = True):
    rbf_network = _build_network()
    data = _training_data()
    rbf_network.fit(data, n_fits)

    in_plotting = _linspace(0.0, MAX_X, N_ITEMS_PLOTTING)
    out_ref = _linspace(0.0, MAX_Y, N_ITEMS_PLOTTING)
    out_rbf = [rbf_network.out_put([x]) for x in in_plotting]

    correlation_ax = _plot_correlation(in_plotting, out_ref, out_rbf)
    kernel_weight_ax = _plot_kernel_weights(rbf_network)

    if show:
        plt.show()

    return rbf_network, [correlation_ax, kernel_weight_ax]


def _plot_correlation(in_plotting: list[float], out_ref: list[float], out_rbf: list[float]) -> plt.Axes:
    _, ax = plt.subplots()
    ax.plot(in_plotting, out_ref, color="black", label="Ref")
    ax.plot(in_plotting, out_rbf, color="gray", label="RBF")
    ax.legend()
    return ax


def _plot_kernel_weights(rbf_network: RbfNetwork) -> plt.Axes:
    _, ax = plt.subplots()
    centers = [rbf_network.kernels.get(i).center_coordinates[0] for i in range(rbf_network.n_kernels())]
    weights = rbf_network.weights.get_array()
    ax.scatter(centers, weights, color="black")
    ax.set_xlabel("x")
    ax.set_ylabel("w")
    return ax


if __name__ == "__main__":
    main()
