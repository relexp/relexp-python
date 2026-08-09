"""End-to-end example: evaluate a fixed policy on the splitting-path grid
with a decaying (here, degenerate-constant) learning rate, and plot the
resulting learned state values as a text-annotated heat map.

Java reference: run.ch3.RunnerPolicyEvaluatorSplittingPath
(C:\\JavaCode\\relexp-java\\src\\run\\java\\ch3\\RunnerPolicyEvaluatorSplittingPath.java)

Java hard-codes both ``NOF_FITS = 1_000`` and the policy choice as a
static field (``static Policy polChosen = Policy.OPTIMAL; // change if
desired``) rather than any kind of argument. Per ch3-test-notes.md
("Runner coverage" -- a required translation decision, not optional),
``main`` accepts ``n_fits``/``policy``/``show`` as overridable keyword
parameters (defaulting to the same book-scale/Java-hard-coded values) so
this runner is testable at small scale, and returns ``(dependencies,
ax)`` rather than only producing side effects.

python -m run.ch3.runner_policy_evaluator_splitting_path
"""
from __future__ import annotations

import matplotlib.pyplot as plt

from src.chapters.ch3.factory.evaluator_dependencies_factory import (
    produce as produce_dependencies,
)
from src.chapters.ch3.factory.state_value_memory_plotter_factory import (
    produce as produce_plotter,
)
from src.chapters.ch3.implem.evaluator_dependencies import EvaluatorDependencies
from src.chapters.ch3.implem.policy_evaluator_splitting_path import (
    PolicyEvaluatorSplittingPath,
)
from src.chapters.ch3.policies.splitting_path_policy import (
    SplittingPathPolicyOptimal,
    SplittingPathPolicyRandom,
)

N_FITS = 10_000
POLICY = "OPTIMAL"  # "OPTIMAL" or "RANDOM" -- change if desired

_POLICY_FACTORIES = {
    "OPTIMAL": SplittingPathPolicyOptimal.of,
    "RANDOM": SplittingPathPolicyRandom.of,
}


def main(
    n_fits: int = N_FITS,
    policy: str = POLICY,
    show: bool = True,
) -> tuple[EvaluatorDependencies, plt.Axes]:
    dependencies = produce_dependencies(n_fits)
    parameters = dependencies.environment.parameters
    chosen_policy = _POLICY_FACTORIES[policy](parameters)

    PolicyEvaluatorSplittingPath.of(dependencies).evaluate(chosen_policy)

    plotter = produce_plotter(parameters, dependencies.memory)
    ax = plotter.plot()
    ax.set_title(f"splitting_path_values{policy}")

    if show:
        plt.show()

    return dependencies, ax


if __name__ == "__main__":
    main()
