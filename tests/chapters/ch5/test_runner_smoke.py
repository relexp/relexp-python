"""Lightweight smoke tests for the ch5 runners.

Java references (C:\\JavaCode\\relexp-java\\src\\run\\java\\ch5):
* RunnerPolicyEvaluationWalk.java -- ``WalkDependenciesFactory.produce()``
  -> ``StatePolicyEvaluationMc.evaluate()`` -> one heat map of the
  learned per-position state values. No return value in Java (prints
  elapsed time, saves+shows a PNG); book-scale n_iterations is baked
  into the factory (10,000, hardcoded).
* RunnerPolicyEvaluationDice.java -- ``DiceDependenciesFactory.dice()``
  -> ``StateActionPolicyEvaluationMc.evaluate()`` -> TWO heat maps (one
  per action T/S, built by projecting the learned state-action memory
  through ``StateDice.isValid()``) + ONE smoothed (window=2500) TD-error
  line chart (single series "Monte Carlo", x-label "Fit", legend
  disabled -- Java: ``styler.setLegendVisible(false)``, since there's
  only one line). Also book-scale-hardcoded (10,000 iterations).
* RunnerPlotErrorVersusIterationForSplittingPath.java -- the chapter's
  headline MC-vs-TD comparison: MC side runs ``StatePolicyEvaluationMc``
  via ``SplittingDependenciesFactory.optimalPolicy(settings)`` with its
  start-state supplier OVERRIDDEN to
  ``StartStateSupplierRandomSplitting`` (n_iterations=20,000, flat
  learning_rate=0.01); TD side runs chapter 3's own
  ``PolicyEvaluatorSplittingPath`` with ``StartStateSupplierGridRandomSplitting``
  (n_fits=10,000). Both error lists are truncated to the first 10,000
  entries (``N_FITS_MAX_PLOTTING``) then smoothed (window=100) and
  plotted together, x-label "Iteration", y-label "Error", lines labeled
  "Monte carlo" / "Policy evaluation".

Per this agent's spec ("do not run long book-scale experiments in
ordinary tests... if a runner is difficult to test because parameters
are hard-coded, document this rather than altering production code"),
this file SPECIFIES that each ``run/ch5/runner_*.py`` module exposes a
``main(...)`` whose iteration-count keyword(s) default to the Java
book-scale constants but are overridable, plus a ``show: bool = True``
keyword to suppress the interactive ``plt.show()`` call -- following the
exact precedent from tests/chapters/ch3/test_runner_smoke.py and
tests/chapters/ch4/test_runner_smoke.py. This is a deliberate translation
requirement, not a guess to be silently discarded.

Return-value contract (a deliberate translation requirement):
* ``runner_policy_evaluation_walk.main(...)`` -> ``(dependencies, ax)``.
* ``runner_policy_evaluation_dice.main(...)`` -> ``(dependencies, axes)``
  where ``axes`` is a 3-item list ``[ax_t, ax_s, ax_error]``.
* ``runner_plot_error_versus_iteration_for_splitting_path.main(...)`` ->
  ``(dependencies_mc, dependencies_td, ax)`` where ``dependencies_mc`` is
  ch5's ``EvaluatorDependencies`` and ``dependencies_td`` is chapter 3's
  own ``EvaluatorDependencies`` (a genuinely different type -- the TD
  side reuses chapter 3's evaluator directly, not a ch5 adapter).

These tests only confirm a SMALL workload runs end-to-end without
raising and produces the expected result shapes/plots -- per
ch5-analysis.md they intentionally avoid exact numeric convergence
assertions at runner scale (that belongs in
test_policy_evaluation_walk.py's dedicated, full-book-scale convergence
test and test_state_policy_evaluation_mc.py's deterministic unit tests,
not here).
"""
import importlib

import matplotlib

matplotlib.use("Agg")

import pytest


# ---------------------------------------------------------------------------
# RunnerPolicyEvaluationWalk
# ---------------------------------------------------------------------------


def test_runner_policy_evaluation_walk_importable():
    module = importlib.import_module("run.ch5.runner_policy_evaluation_walk")
    assert hasattr(module, "main")


def test_runner_policy_evaluation_walk_runs_a_small_workload():
    module = importlib.import_module("run.ch5.runner_policy_evaluation_walk")
    dependencies, ax = module.main(n_iterations=200, show=False)
    assert not dependencies.state_memory.is_empty()
    assert ax.figure is not None


# ---------------------------------------------------------------------------
# RunnerPolicyEvaluationDice
# ---------------------------------------------------------------------------


def test_runner_policy_evaluation_dice_importable():
    module = importlib.import_module("run.ch5.runner_policy_evaluation_dice")
    assert hasattr(module, "main")


def test_runner_policy_evaluation_dice_runs_a_small_workload():
    module = importlib.import_module("run.ch5.runner_policy_evaluation_dice")
    dependencies, axes = module.main(n_iterations=200, show=False)
    assert not dependencies.state_action_memory.is_empty()
    assert len(axes) == 3
    for ax in axes:
        assert ax.figure is not None


def test_runner_policy_evaluation_dice_error_list_reflects_the_small_workload():
    module = importlib.import_module("run.ch5.runner_policy_evaluation_dice")
    dependencies, _axes = module.main(n_iterations=200, show=False)
    assert len(dependencies.error_list) > 0


# ---------------------------------------------------------------------------
# RunnerPlotErrorVersusIterationForSplittingPath
# ---------------------------------------------------------------------------


def test_runner_plot_error_versus_iteration_for_splitting_path_importable():
    module = importlib.import_module(
        "run.ch5.runner_plot_error_versus_iteration_for_splitting_path"
    )
    assert hasattr(module, "main")


def test_runner_plot_error_versus_iteration_for_splitting_path_runs_a_small_workload():
    module = importlib.import_module(
        "run.ch5.runner_plot_error_versus_iteration_for_splitting_path"
    )
    dependencies_mc, dependencies_td, ax = module.main(
        n_iterations_mc=100, n_fits_td=100, show=False
    )
    assert len(dependencies_mc.error_list) > 0
    assert len(dependencies_td.error_list) > 0
    assert ax.figure is not None
    assert len(ax.lines) == 2


def test_runner_plot_error_versus_iteration_for_splitting_path_uses_the_random_start_state_supplier():
    """The MC side's dependencies must have their start-state supplier
    OVERRIDDEN from the factory default (most-left, fixed at (0,1)) to
    the random supplier -- confirms
    ``.withStartStateSupplier(StartStateSupplierRandomSplitting.create())``
    was actually translated, not silently dropped, by checking the
    supplier draws more than one distinct state over several calls."""
    module = importlib.import_module(
        "run.ch5.runner_plot_error_versus_iteration_for_splitting_path"
    )
    dependencies_mc, _dependencies_td, _ax = module.main(
        n_iterations_mc=50, n_fits_td=50, show=False
    )
    draws = {dependencies_mc.start_state_supplier.get_start_state() for _ in range(50)}
    assert len(draws) > 1
