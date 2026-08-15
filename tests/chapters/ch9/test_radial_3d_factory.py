"""Tests for src.chapters.ch9.factory.radial_3d_factory.

Java reference: chapters.ch9.factory.Radial3dFactory
(C:\\JavaCode\\relexp-java\\src\\main\\java\\chapters\\ch9\\factory\\Radial3dFactory.java).

No Java test exists for this factory (ch9-analysis.md section 7); added
here since it builds the 400-kernel (20x20) grid consumed by
RunnerRadialBasis3dFunction, and getting the sigma/grid-shape formulas
wrong would silently distort that runner's heat-map comparison.

N_KERNELS_EACH_DIM=20, K_SIGMA=0.5, sigma = K_SIGMA * (range /
(nKernels-1)) per axis (sigma scales with inter-kernel spacing), over
x in [-3, 3], y in [0, 7], LENGTH=50 points each axis.

Assumed module path: ``src/chapters/ch9/factory/radial_3d_factory.py``,
functions ``create_kernels()``, ``create_train_data(fn)``,
``create_array_data(fn)``, ``get_x_data()``, ``get_y_data()``.
"""
import pytest

from src.chapters.ch9.factory import radial_3d_factory as f

N_KERNELS_EACH_DIM = 20
LENGTH = 50


def test_get_x_data_has_the_documented_length_and_range():
    xs = f.get_x_data()
    assert len(xs) == LENGTH
    assert xs[0] == pytest.approx(-3.0)
    assert xs[-1] == pytest.approx(3.0)


def test_get_y_data_has_the_documented_length_and_range():
    ys = f.get_y_data()
    assert len(ys) == LENGTH
    assert ys[0] == pytest.approx(0.0)
    assert ys[-1] == pytest.approx(7.0)


def test_create_kernels_builds_a_400_kernel_grid():
    kernels = f.create_kernels()
    assert kernels.size() == N_KERNELS_EACH_DIM * N_KERNELS_EACH_DIM


def test_create_kernels_sigma_scales_with_inter_kernel_spacing():
    """sigma = K_SIGMA * (range / (nKernels - 1)); K_SIGMA=0.5.
    x range = 6 (from -3 to 3), y range = 7 (from 0 to 7)."""
    kernels = f.create_kernels()
    expected_sigma_x = 0.5 * (6.0 / (N_KERNELS_EACH_DIM - 1))
    expected_sigma_y = 0.5 * (7.0 / (N_KERNELS_EACH_DIM - 1))
    first_kernel = kernels.get(0)
    gamma_x = first_kernel.gammas[0]
    gamma_y = first_kernel.gammas[1]
    sigma_x = (1 / (2 * gamma_x)) ** 0.5
    sigma_y = (1 / (2 * gamma_y)) ** 0.5
    assert sigma_x == pytest.approx(expected_sigma_x, rel=1e-6)
    assert sigma_y == pytest.approx(expected_sigma_y, rel=1e-6)


def test_create_train_data_covers_the_full_grid():
    fn = lambda x, y: x + y
    data = f.create_train_data(fn)
    assert data.n_samples() == LENGTH * LENGTH


def test_create_train_data_outputs_match_the_supplied_function():
    fn = lambda x, y: 10 * x - y
    data = f.create_train_data(fn)
    for i in range(0, data.n_samples(), 137):  # sample a subset for speed
        x, y = data.input_as_list(i)
        assert data.output(i) == pytest.approx(fn(x, y))


def test_create_array_data_has_the_documented_shape():
    fn = lambda x, y: 1.0
    grid = f.create_array_data(fn)
    assert len(grid) == LENGTH
    assert len(grid[0]) == LENGTH
