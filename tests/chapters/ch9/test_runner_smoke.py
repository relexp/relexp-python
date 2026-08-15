"""Lightweight smoke tests for the five ch9 runners.

Java references (C:\\JavaCode\\relexp-java\\src\\run\\java\\ch9\\):
RunnerLinearFitter.java, RunnerPlotSingleRbf.java,
RunnerRadialBasis1dLineOnlyMiniBatch.java,
RunnerRadialBasis3dFunction.java, RunnerTrainerNeuralOneDimensional.java.

Per CLAUDE.md ("Runner smoke tests should use small workloads where
practical") and this agent's spec ("Do not run long book-scale
experiments in ordinary tests"), every runner ``main()`` below is
assumed -- per ch8 precedent
(``run/ch8/runner_trainer_parking.py``'s overridable ``max_steps``) --
to accept small-workload keyword overrides plus a ``show: bool`` flag,
since none of these five Java runners has a Java-side lightweight
parameters factory to fall back on (ch9-analysis.md section 7: chapter 9
has no full-runner-scale Java regression test at all, unlike ch8's
TestCorrectPolicyWhenTrained). If the chapter-converter finds any of
these workload sizes hard-coded and impractical to override without
changing runner semantics, that should be documented in
ch9-test-notes.md rather than silently worked around.

Assumed ``run/ch9/`` module names and ``main()`` signatures/returns are
documented per runner below.
"""
import importlib

import matplotlib

matplotlib.use("Agg")

import pytest


# ---------------------------------------------------------------------------
# runner_linear_fitter -- RunnerLinearFitter.java
# main(n_epochs=100, batch_size=1, min_x=0.0, max_x=5.0, learning_rate=0.1,
#      show=True) -> (fitter, data, errors, axes)
# axes: [scatter_and_line_ax, error_chart_ax]  (ch9-analysis.md section 8)
# NOTE: unlike Java (which saves under the buggy ch11() path -- see
# ch9-analysis.md sections 2/6/10), the Python runner should not
# reproduce that cross-chapter path mix-up; no assertion here depends on
# the save path since Python plotting returns Axes rather than saving by
# default (CLAUDE.md plotting conventions).
# ---------------------------------------------------------------------------


def test_runner_linear_fitter_importable():
    module = importlib.import_module("run.ch9.runner_linear_fitter")
    assert hasattr(module, "main")


def test_runner_linear_fitter_runs_a_small_workload():
    module = importlib.import_module("run.ch9.runner_linear_fitter")
    fitter, data, errors, axes = module.main(n_epochs=20, batch_size=1, show=False)
    assert data.n_samples() == 20  # TrainDataLinearFitterFactory's fixed 20-point set
    assert len(errors) == 20
    assert len(axes) == 2


def test_runner_linear_fitter_error_chart_is_labeled_per_section_8():
    module = importlib.import_module("run.ch9.runner_linear_fitter")
    _fitter, _data, _errors, axes = module.main(n_epochs=20, batch_size=1, show=False)
    error_ax = axes[1]
    assert error_ax.get_xlabel() == "Iteration"
    assert error_ax.get_ylabel() == "Loss"


def test_runner_linear_fitter_error_decreases_over_the_small_run():
    # NOTE: learning_rate=0.1 matches Java's RunnerLinearFitter.LEARNING_RATE
    # (ch9-analysis.md section 3) and this runner's own default. At
    # batch_size=20 (== n_samples, i.e. full-batch) on this data set's
    # x-range [0, 5], the design matrix X^T X / n for phi=[1, x] has
    # eigenvalues ~9.1 and ~0.23, giving a gradient-descent stability bound
    # of learning_rate < 2/9.1 ~= 0.22 (see ch9-fix-log.md). The previous
    # value of 0.5 was well outside that bound and made full-batch descent
    # diverge (error -> ~1e28) regardless of implementation correctness --
    # a test-parameter bug, not a production bug. 0.1 is safely stable and
    # still gives a strong, measurable error decrease over 50 epochs.
    module = importlib.import_module("run.ch9.runner_linear_fitter")
    _fitter, _data, errors, _axes = module.main(
        n_epochs=50, batch_size=20, learning_rate=0.1, show=False)
    assert errors[-1] < errors[0]


# ---------------------------------------------------------------------------
# runner_plot_single_rbf -- RunnerPlotSingleRbf.java
# main(show=True) -> ax  (single chart, 3 lines, one per sigma; no
# training, purely a visualization utility, so no workload-size override
# is needed)
# ---------------------------------------------------------------------------


def test_runner_plot_single_rbf_importable():
    module = importlib.import_module("run.ch9.runner_plot_single_rbf")
    assert hasattr(module, "main")


def test_runner_plot_single_rbf_plots_three_sigma_curves():
    module = importlib.import_module("run.ch9.runner_plot_single_rbf")
    ax = module.main(show=False)
    assert len(ax.lines) == 3
    assert ax.get_ylabel() == "Activation"


# ---------------------------------------------------------------------------
# runner_radial_basis_1d_line_only_mini_batch --
# RunnerRadialBasis1dLineOnlyMiniBatch.java
# main(n_fits=1000, show=True) -> (rbf_network, axes)
# axes: [correlation_ax, kernel_weight_ax]  (ch9-analysis.md section 8)
# N_KERNELS=6 is fixed by the runner's own constant, not overridable.
# ---------------------------------------------------------------------------


def test_runner_radial_basis_1d_importable():
    module = importlib.import_module("run.ch9.runner_radial_basis_1d_line_only_mini_batch")
    assert hasattr(module, "main")


def test_runner_radial_basis_1d_runs_a_small_workload():
    module = importlib.import_module("run.ch9.runner_radial_basis_1d_line_only_mini_batch")
    rbf_network, axes = module.main(n_fits=50, show=False)
    assert rbf_network.n_kernels() == 6
    assert len(axes) == 2


def test_runner_radial_basis_1d_correlation_chart_has_ref_and_rbf_lines():
    module = importlib.import_module("run.ch9.runner_radial_basis_1d_line_only_mini_batch")
    _rbf_network, axes = module.main(n_fits=50, show=False)
    correlation_ax = axes[0]
    assert len(correlation_ax.lines) == 2


def test_runner_radial_basis_1d_kernel_weight_chart_has_one_point_per_kernel():
    module = importlib.import_module("run.ch9.runner_radial_basis_1d_line_only_mini_batch")
    rbf_network, axes = module.main(n_fits=50, show=False)
    kernel_weight_ax = axes[1]
    n_points = sum(len(line.get_xdata()) for line in kernel_weight_ax.lines) or sum(
        len(c.get_offsets()) for c in kernel_weight_ax.collections)
    assert n_points == rbf_network.n_kernels()


# ---------------------------------------------------------------------------
# runner_radial_basis_3d_function -- RunnerRadialBasis3dFunction.java
# main(n_fits=500, show=True) -> (rbfn, axes)
# axes: [reference_heatmap_ax, rbf_heatmap_ax]  (ch9-analysis.md section 8)
# ---------------------------------------------------------------------------


def test_runner_radial_basis_3d_importable():
    module = importlib.import_module("run.ch9.runner_radial_basis_3d_function")
    assert hasattr(module, "main")


def test_runner_radial_basis_3d_runs_a_small_workload():
    module = importlib.import_module("run.ch9.runner_radial_basis_3d_function")
    rbfn, axes = module.main(n_fits=5, show=False)
    assert rbfn.n_kernels() == 400  # Radial3dFactory's fixed 20x20 grid
    assert len(axes) == 2


def test_runner_radial_basis_3d_produces_two_heat_maps():
    module = importlib.import_module("run.ch9.runner_radial_basis_3d_function")
    _rbfn, axes = module.main(n_fits=5, show=False)
    for ax in axes:
        assert len(ax.images) > 0 or len(ax.collections) > 0


# ---------------------------------------------------------------------------
# runner_trainer_neural_one_dimensional --
# RunnerTrainerNeuralOneDimensional.java
# main(n_iter=100, n_samples=100, use_working_init=True, show=True)
#   -> (net, recorder, axes)
# axes: [correlation_ax, loss_ax, pred1_ax, pred10_ax]  (4 total, per
# ch9-analysis.md section 8: 1 correlation chart + LOSS/PRED1/PRED10
# error bands)
#
# ``use_working_init`` is a Python-only addition (Java hard-codes
# ``NeuralNetBuilder.buildWillWork()`` and only *documents*, via a code
# comment, that a reader can manually swap in ``buildWillFail()`` to see
# the dead-ReLU demo -- ch9-analysis.md section 3). Exposing it as a
# parameter lets this test exercise both paths without editing
# production code, consistent with ch8's precedent of adding override
# parameters absent from the Java source for testability.
# ---------------------------------------------------------------------------


def test_runner_trainer_neural_importable():
    module = importlib.import_module("run.ch9.runner_trainer_neural_one_dimensional")
    assert hasattr(module, "main")


def test_runner_trainer_neural_runs_a_small_workload():
    module = importlib.import_module("run.ch9.runner_trainer_neural_one_dimensional")
    net, recorder, axes = module.main(n_iter=20, n_samples=20, show=False)
    assert len(recorder.measures_list) == 20
    assert len(axes) == 4
    assert net is not None


def test_runner_trainer_neural_working_init_moves_predictions_toward_identity():
    module = importlib.import_module("run.ch9.runner_trainer_neural_one_dimensional")
    net, _recorder, _axes = module.main(
        n_iter=500, n_samples=30, use_working_init=True, show=False)
    assert net.forward(1.0) == pytest.approx(1.0, abs=0.5)
    assert net.forward(10.0) == pytest.approx(10.0, abs=0.5)


def test_runner_trainer_neural_failing_init_keeps_loss_trajectory_flat():
    """Runner-level integration test of the dead-ReLU demo
    (ch9-analysis.md section 3's documented-but-unexercised failure
    path): with the negative-constant init, the recorded LOSS trajectory
    must be constant across every recorded iteration."""
    module = importlib.import_module("run.ch9.runner_trainer_neural_one_dimensional")
    _net, recorder, _axes = module.main(
        n_iter=20, n_samples=20, use_working_init=False, show=False)

    from src.chapters.ch9.plotting.measures_one_dim_regression_neural_enum import (
        MeasuresOneDimRegressionNeuralEnum,
    )

    loss_trajectory = recorder.trajectory(MeasuresOneDimRegressionNeuralEnum.LOSS)
    assert loss_trajectory == pytest.approx([loss_trajectory[0]] * len(loss_trajectory), abs=1e-9)
