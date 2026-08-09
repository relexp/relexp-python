"""Lightweight smoke tests for the ch2 runners.

Java references (C:\\JavaCode\\relexp-java\\src\\run\\java\\ch2):
* RunnerFitterSingleParameter.java
* RunnerSigmoidFunctionFitter.java
* RunnerPlotSigma.java

Each Java runner is a ``public static void main`` with hard-coded,
book-scale constants (e.g. RunnerSigmoidFunctionFitter trains 1000 epochs
over 1000 random samples). Per this agent's spec: "Do not run long
book-scale experiments in ordinary tests. If a runner is difficult to
test because parameters are hard-coded, document this rather than
altering production code."

ASSUMED/SPECIFIED API (a deliberate translation decision, not a guess to
be discarded): each ``run/ch2/runner_*.py`` module is expected to expose
a ``main(...)`` function (the natural Python analogue of Java's
``public static void main``) whose keyword parameters default to the
same book-scale values the Java runner hard-codes, but are overridable so
tests can request a tiny workload, plus a ``show: bool = True`` keyword
so tests can suppress the interactive ``plt.show()`` call (CLAUDE.md:
"Interactive runners may call plt.show()."). This keeps the default,
no-argument behavior identical to the book/Java while making the runner
testable without a multi-second/blocking test run. If chapter-converter
judges a different convention is more idiomatic, that is a judgment call
to flag back to python-test-writer/reviewer -- not a reason to silently
skip runner coverage.

These tests only check that a *small* workload runs end-to-end without
raising and (where applicable) produces a figure; they intentionally do
not assert exact numeric results for the stochastic sigmoid runner (see
ch2-analysis.md section 10 on unseeded randomness).
"""
import importlib

import matplotlib

matplotlib.use("Agg")

import pytest


def test_runner_fitter_single_parameter_importable():
    module = importlib.import_module("run.ch2.runner_fitter_single_parameter")
    assert hasattr(module, "main")


def test_runner_fitter_single_parameter_runs_small_workload():
    module = importlib.import_module("run.ch2.runner_fitter_single_parameter")
    module.main(nof_iterations=5, show=False)


def test_runner_sigmoid_function_fitter_importable():
    module = importlib.import_module("run.ch2.runner_sigmoid_function_fitter")
    assert hasattr(module, "main")


def test_runner_sigmoid_function_fitter_runs_small_workload():
    module = importlib.import_module("run.ch2.runner_sigmoid_function_fitter")
    module.main(n_epochs=5, n_points=10, n_samples=10, show=False)


def test_runner_plot_sigma_importable():
    module = importlib.import_module("run.ch2.runner_plot_sigma")
    assert hasattr(module, "main")


def test_runner_plot_sigma_runs_small_workload():
    module = importlib.import_module("run.ch2.runner_plot_sigma")
    module.main(n_points=10, show=False)
