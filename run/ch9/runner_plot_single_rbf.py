"""Plots a single RBF kernel's un-normalized Gaussian activation curve for
three different sigmas, illustrating how sigma widens/narrows the bump.
Purely a visualization utility -- no training.

Non-obvious: the single kernel's center is always x=0 (not x=MAX_X),
since building a 1-point linspace over ``[0, MAX_X]`` collapses to its
start value.

Run via: python -m run.ch9.runner_plot_single_rbf
"""
from __future__ import annotations

import matplotlib.pyplot as plt

from src.core.nextlevelrl.radial_basis.kernels import Kernels
from src.core.nextlevelrl.radial_basis.rbf_network import RbfNetwork

MIN_X = -3.0
MAX_X = 3.0
MAX_Y = 1.0
SIGMAS = [0.5, 1.0, 2.0]
N_POINTS = 50


def _create_one_kernel_rbf(sigma: float) -> RbfNetwork:
    dummy_learning_rate = 1.0
    centers = [0.0]
    kernels = Kernels.empty()
    kernels.add_kernels_with_centers_and_sigmas(centers, [sigma])
    rbf = RbfNetwork.of(kernels, dummy_learning_rate, 2)
    rbf.set_weights([MAX_Y])
    return rbf


def main(show: bool = True) -> plt.Axes:
    in_list = [MIN_X + i * (MAX_X - MIN_X) / (N_POINTS - 1) for i in range(N_POINTS)]

    _, ax = plt.subplots()
    for sigma in SIGMAS:
        rbf = _create_one_kernel_rbf(sigma)
        out_list = [rbf.out_put_no_normalize([x]) for x in in_list]
        ax.plot(in_list, out_list, label=f"sigma={sigma}")
    ax.set_ylabel("Activation")
    ax.legend()

    if show:
        plt.show()

    return ax


if __name__ == "__main__":
    main()
