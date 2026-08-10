"""Translated from TestPolicyEvaluationWalk.java
(C:\\JavaCode\\relexp-java\\src\\test\\java\\chapters\\ch5\\TestPolicyEvaluationWalk.java).

Runs the FULL ``StatePolicyEvaluationMc`` via
``WalkDependenciesFactory.produce()`` (Java: 10,000 iterations, flat
learning rate 0.001, gamma=1) and asserts the converged state values
with tolerance 1e-1, matching Java exactly: this is the classic
linear-interpolation result for a symmetric random walk between a -1
(x=1) and +1 (x=5) absorbing boundary -- values -1, -0.5, 0, 0.5, 1 at
x=1..5.

This is a genuine convergence/correctness test (the policy is a fully
random, unseeded fixed policy -- see ``PolicyMcWalk``), not a smoke
test, so it uses the same tolerance-based, non-exact-value assertion
style as Java (and as this codebase's ch4 convergence tests). Per this
agent's spec, tolerances are NOT to be widened beyond what Java itself
uses (``TOL=1e-1``).

The Java test runs the real, hardcoded book-scale factory config (no
override) since ``TestPolicyEvaluationWalk`` itself does exactly that --
translated faithfully rather than substituted with an artificially small
workload, since this specific test's whole point is verifying
convergence, and 10,000 iterations of a 3-state random walk is fast.
"""
import pytest

from src.chapters.ch5.domain.policy_evaluator.state_policy_evaluation_mc import (
    StatePolicyEvaluationMc,
)
from src.chapters.ch5.factory.walk_dependencies_factory import produce
from src.chapters.ch5.implem.walk.state_walk import StateWalk

TOL = 1e-1


@pytest.fixture(scope="module")
def evaluated():
    evaluator = StatePolicyEvaluationMc.of(produce())
    evaluator.evaluate()
    return evaluator


def test_converges_to_the_linear_interpolation_values(evaluated):
    memory = evaluated.dependencies.state_memory
    assert memory.read(StateWalk.of(2)) == pytest.approx(-0.5, abs=TOL)
    assert memory.read(StateWalk.of(3)) == pytest.approx(0.0, abs=TOL)
    assert memory.read(StateWalk.of(4)) == pytest.approx(0.5, abs=TOL)
