"""Lightweight smoke tests for the ch3 runners.

Java references (C:\\JavaCode\\relexp-java\\src\\run\\java\\ch3):
* RunnerPolicyEvaluatorSplittingPath.java
* RunnerLogarithmicDecay.java

Both Java runners are ``public static void main`` methods with
book-scale, HARD-CODED constants (``NOF_FITS = 1_000``;
``ITERATION_END = 10_001``) and, for
``RunnerPolicyEvaluatorSplittingPath``, a hard-coded STATIC FIELD
choosing the policy (``static Policy polChosen = Policy.OPTIMAL;``,
"change if desired" -- not a CLI/method argument in Java at all).

Per this agent's spec: "Do not run long book-scale experiments in
ordinary tests. If a runner is difficult to test because parameters are
hard-coded, document this rather than altering production code --
chapter-converter/chapter-fixer will need to make runners accept
parameters if necessary." Following the precedent already established by
ch2 (see tests/chapters/ch2/test_runner_smoke.py's own note on this
exact point), this test file SPECIFIES that both
``run/ch3/runner_*.py`` modules expose a ``main(...)`` function whose
keyword parameters default to the same book-scale/Java-hard-coded values
but are overridable -- including, for the policy-evaluator runner, the
POLICY CHOICE itself (Java hard-codes this as a static field; the Python
runner is expected to accept it as a parameter instead, matching
CLAUDE.md's instruction to keep runners "small" while remaining fully
testable) -- plus a ``show: bool = True`` keyword so tests can suppress
the interactive ``plt.show()`` call. This is a deliberate translation
requirement flagged for chapter-converter, not a guess to be silently
discarded.

Expected return values (so tests, and any future interactive use, can
inspect results without re-deriving them):
* ``runner_policy_evaluator_splitting_path.main(...)`` returns
  ``(dependencies, ax)`` -- the fitted ``EvaluatorDependencies`` (memory,
  error_list) and the heat-map ``Axes``.
* ``runner_logarithmic_decay.main(...)`` returns the line-chart ``Axes``.

These tests only check that a SMALL workload runs end-to-end without
raising and produces the expected result shapes/plots; per
ch3-analysis.md section 10 they intentionally avoid exact numeric
assertions on the OPTIMAL-vs-RANDOM policy comparison at large scale
(that belongs in test_policy_evaluator_splitting_path.py's deterministic
unit tests, not here).
"""
import importlib

import matplotlib

matplotlib.use("Agg")

import pytest

from src.core.gridrl.state_grid import StateGrid


def test_runner_policy_evaluator_importable():
    module = importlib.import_module(
        "run.ch3.runner_policy_evaluator_splitting_path"
    )
    assert hasattr(module, "main")


def test_runner_policy_evaluator_runs_a_small_optimal_workload():
    module = importlib.import_module(
        "run.ch3.runner_policy_evaluator_splitting_path"
    )
    dependencies, ax = module.main(n_fits=20, policy="OPTIMAL", show=False)
    assert len(dependencies.error_list) == 20
    assert not dependencies.memory.is_empty()
    assert ax.figure is not None


def test_runner_policy_evaluator_runs_a_small_random_workload():
    module = importlib.import_module(
        "run.ch3.runner_policy_evaluator_splitting_path"
    )
    dependencies, ax = module.main(n_fits=20, policy="RANDOM", show=False)
    assert len(dependencies.error_list) == 20
    assert ax.figure is not None


def test_runner_policy_evaluator_optimal_policy_learns_toward_the_coin_goal():
    """A very small end-to-end sanity check on OBSERVABLE runner behavior
    (not exact values): after enough fits with the deterministic optimal
    policy, the state adjacent to the coin goal should have learned a
    positive value (it bootstraps, eventually, off the 1.0 reward)."""
    module = importlib.import_module(
        "run.ch3.runner_policy_evaluator_splitting_path"
    )
    dependencies, _ax = module.main(n_fits=500, policy="OPTIMAL", show=False)
    assert dependencies.memory.read(StateGrid.of(4, 2)) > 0.0


def test_runner_logarithmic_decay_importable():
    module = importlib.import_module("run.ch3.runner_logarithmic_decay")
    assert hasattr(module, "main")


def test_runner_logarithmic_decay_runs_a_small_workload():
    module = importlib.import_module("run.ch3.runner_logarithmic_decay")
    ax = module.main(starts=[90.0, 50.0, 10.0], out_end=0.01, iteration_end=51, show=False)
    assert len(ax.lines) == 3
    assert ax.figure is not None
