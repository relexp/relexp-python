"""Tests for chapters.ch11's ``AgentEvaluator`` -- evaluates a trained
agent's failure rate over many non-exploring episodes, and plots a single
simulated episode's acceleration/speed/position over time.

Java reference: chapters.ch11.plotting.AgentEvaluator
(C:\\JavaCode\\relexp-java\\src\\main\\java\\chapters\\ch11\\plotting\\AgentEvaluator.java).
No Java test exists for this class (ch11-analysis.md section 7); added
per CLAUDE.md/this agent's spec.

``fraction_fails`` always uses ``choose_action_no_exploration`` (the
deterministic Gaussian mean, ch11-analysis.md section 6) -- for a
zero-weight agent the mean action is always exactly 0 (no thrust), so
starting from ``StartStateSupplierRandomHeightZeroSpeed`` (random height,
zero speed) the lander free-falls under gravity alone. This does NOT
always crash: with the default parameters (``g=1.62``, ``dt=0.2``,
``spd_limit_crash=1.0``), a start height ``y < 0.3888`` (out of the full
``[0, y_max=5]`` draw range, i.e. ~7.8% of episodes) touches down within
3 steps, before free-fall speed exceeds the crash limit, and lands
softly. See ``claude/translation/ch11-fix-log.md`` for the derivation
and a 20000-episode empirical confirmation (~92.5% fail rate, not 100%).
With only ``N_EVALS=10`` draws, asserting the fraction is *exactly* 1.0
is flaky (fails ~40-55% of test runs, since the chance of getting zero
soft landings in 10 draws is well under 1). The assertion below instead
checks that the vast majority of the 10 episodes fail (``>= 0.6``,
i.e. at most 4 of 10 land safely) -- a threshold chosen so that, given
the true ~92.2% per-episode fail probability, the test's own false-
failure rate is about 1 in 2000 runs (binomial tail, see fix log), while
still meaningfully asserting "an untrained/random agent fails the
overwhelming majority of the time" rather than merely "passes once".

``plot_and_save_pic_from_simulation`` becomes ``plot_simulation`` here
(no file-saving path layer per CLAUDE.md/ch11-analysis.md section 4/9,
Python returns an ``Axes``): x-axis = time (s); three named series --
Acceleration, Speed, Position -- sharing one y-axis (ch11-analysis.md
section 8).

Assumed module path: ``src/chapters/ch11/plotting/agent_evaluator.py``
(``AgentEvaluator.of(dependencies, start_state_supplier=None)``,
``fraction_fails(n_evals) -> float``, ``plot_simulation(ax=None) ->
Axes``).
"""
import dataclasses

import matplotlib

matplotlib.use("Agg")

import pytest

from src.chapters.ch11.domain.agent.agent_lunar import AgentLunar
from src.chapters.ch11.domain.environment.environment_lunar import EnvironmentLunar
from src.chapters.ch11.domain.environment.start_state_suppliers import (
    StartStateSupplierRandomHeightZeroSpeed,
)
from src.chapters.ch11.domain.trainer.trainer_dependencies_lunar import TrainerDependencies
from src.chapters.ch11.factory.lunar_agent_params_factory import new_default as new_default_agent_params
from src.chapters.ch11.factory.lunar_env_params_factory import produce_default as produce_default_env
from src.chapters.ch11.factory.trainer_params_factory import new_default as new_default_trainer_params
from src.chapters.ch11.plotting.agent_evaluator import AgentEvaluator

N_EVALS = 10
# See module docstring / claude/translation/ch11-fix-log.md: the true
# per-episode fail rate is ~92.2%, not 100%, so this must be a threshold,
# not an exact-equality check against 1.0.
MIN_FAIL_FRACTION = 0.6


@pytest.fixture
def dependencies():
    ep = produce_default_env()
    ap = new_default_agent_params(ep)
    tp = dataclasses.replace(new_default_trainer_params(), n_steps_max=20)
    return TrainerDependencies(
        agent=AgentLunar.zero_weights(ap, tp, ep),
        environment=EnvironmentLunar.create_default(),
        trainer_parameters=tp,
        start_state_supplier=StartStateSupplierRandomHeightZeroSpeed.create(ep),
    )


def test_fraction_fails_is_mostly_one_for_an_untrained_zero_weight_agent(dependencies):
    evaluator = AgentEvaluator.of(dependencies)
    assert evaluator.fraction_fails(N_EVALS) >= MIN_FAIL_FRACTION


def test_fraction_fails_uses_the_given_start_state_supplier_override(dependencies):
    """``of(dependencies, start_state_supplier)`` swaps in a different
    supplier without mutating the original dependencies object."""
    override_supplier = StartStateSupplierRandomHeightZeroSpeed.create(dependencies.environment.parameters)
    evaluator = AgentEvaluator.of(dependencies, override_supplier)
    assert evaluator.dependencies.start_state_supplier is override_supplier
    assert evaluator.fraction_fails(N_EVALS) >= MIN_FAIL_FRACTION


def test_plot_simulation_has_three_lines_and_time_on_x_axis(dependencies):
    evaluator = AgentEvaluator.of(dependencies)
    ax = evaluator.plot_simulation()
    assert len(ax.lines) == 3
    assert ax.get_xlabel() == "Time (s)"


def test_plot_simulation_legend_names_the_three_series(dependencies):
    evaluator = AgentEvaluator.of(dependencies)
    ax = evaluator.plot_simulation()
    legend = ax.get_legend()
    assert legend is not None
    labels = {text.get_text() for text in legend.get_texts()}
    assert any("Accel" in label or "Acc" in label for label in labels)
    assert any("Speed" in label for label in labels)
    assert any("Pos" in label for label in labels)
