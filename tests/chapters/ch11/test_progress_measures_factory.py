"""Tests for chapters.ch11's ``ProgressMeasuresFactory`` -- builds one
``ProgressMeasures`` summary per episode from its experiences and
(optionally) the episode's precomputed ``MultiStepResult`` list.

Java reference: chapters.ch11.factory.ProgressMeasuresFactory
(C:\\JavaCode\\relexp-java\\src\\main\\java\\chapters\\ch11\\factory\\ProgressMeasuresFactory.java).
No Java test exists for this class (ch11-analysis.md section 7); added
per CLAUDE.md/this agent's spec.

Two behaviors pinned deliberately here (ch11-analysis.md section 2):
1. When ``results`` (the episode's ``MultiStepResult`` list) is ``None``/
   absent, ``grad_mean``/``grad_mean_clipped`` default to 0 for every
   experience -- a defensive branch never exercised by the real training
   loop (``msrs`` is always available there), but part of the documented
   contract.
2. ``grad_mean_clipped`` is populated with the SAME value as ``grad_mean``
   (both derived from the CLIPPED gradient) -- this matches Java exactly
   and is NOT a translation bug to "fix" into two genuinely different
   quantities.

Assumed module path: ``src/chapters/ch11/factory/progress_measures_factory.py``
(``ProgressMeasuresFactory.of(dependencies).get_measures(experiences:
list[ExperienceLunar], results: list[MultiStepResult] | None) ->
ProgressMeasures``).
"""
import pytest

from src.chapters.ch11.domain.agent.agent_lunar import AgentLunar
from src.chapters.ch11.domain.environment.environment_lunar import EnvironmentLunar
from src.chapters.ch11.domain.environment.start_state_suppliers import (
    StartStateSupplierRandomHeightZeroSpeed,
)
from src.chapters.ch11.domain.environment.state_lunar import StateLunar
from src.chapters.ch11.domain.trainer.experience_lunar import ExperienceLunar
from src.chapters.ch11.domain.trainer.multi_step_results_generator import MultiStepResultsGenerator
from src.chapters.ch11.domain.trainer.trainer_dependencies_lunar import TrainerDependencies
from src.chapters.ch11.factory.lunar_agent_params_factory import new_default as new_default_agent_params
from src.chapters.ch11.factory.lunar_env_params_factory import produce_default as produce_default_env
from src.chapters.ch11.factory.progress_measures_factory import ProgressMeasuresFactory
from src.chapters.ch11.factory.trainer_params_factory import new_default as new_default_trainer_params


@pytest.fixture
def dependencies():
    ep = produce_default_env()
    ap = new_default_agent_params(ep)
    tp = new_default_trainer_params()
    return TrainerDependencies(
        agent=AgentLunar.zero_weights(ap, tp, ep),
        environment=EnvironmentLunar.create_default(),
        trainer_parameters=tp,
        start_state_supplier=StartStateSupplierRandomHeightZeroSpeed.create(ep),
    )


def _one_step_episode(dependencies, action):
    state0 = StateLunar.of(4.0, 0.0)
    step_return = dependencies.environment.step(state0, action)
    experiences = [ExperienceLunar.of(state0, action, step_return)]
    results = MultiStepResultsGenerator.of(dependencies).generate(experiences)
    return experiences, results


def test_sum_rewards_and_n_steps_pass_through_episode_info(dependencies):
    experiences, results = _one_step_episode(dependencies, action=0.0)
    measures = ProgressMeasuresFactory.of(dependencies).get_measures(experiences, results)

    assert measures.n_steps == 1
    assert measures.sum_rewards == pytest.approx(sum(e.reward() for e in experiences))


def test_td_error_is_the_absolute_one_step_td_error(dependencies):
    """action == actor mean (both zero for a zero-weight actor), so the
    greedy 1-step TD error (td_best_action) must equal the recorded
    experience's own TD error exactly -- same transition either way."""
    experiences, results = _one_step_episode(dependencies, action=0.0)
    measures = ProgressMeasuresFactory.of(dependencies).get_measures(experiences, results)

    reward = experiences[0].reward()
    gamma = dependencies.trainer_parameters.gamma
    expected_td = abs(reward + gamma * 0.0 - 0.0)  # V(s')=V(s)=0 for a zero-weight critic

    assert measures.td_error == pytest.approx(expected_td)
    assert measures.td_error_clipped == pytest.approx(expected_td)  # well within td_max, unclipped
    assert measures.td_best_action == pytest.approx(expected_td)


def test_grad_mean_is_zero_when_action_equals_the_actor_mean(dependencies):
    experiences, results = _one_step_episode(dependencies, action=0.0)
    measures = ProgressMeasuresFactory.of(dependencies).get_measures(experiences, results)

    assert measures.grad_mean == pytest.approx(0.0)
    assert measures.grad_mean_clipped == pytest.approx(0.0)


def test_grad_mean_defaults_to_zero_when_results_is_absent(dependencies):
    """The defensive branch: with msrs=None, grad_mean/grad_mean_clipped
    must be forced to 0 even though the underlying gradient (action !=
    mean here) would otherwise be nonzero."""
    experiences, results = _one_step_episode(dependencies, action=0.5)

    measures_without_results = ProgressMeasuresFactory.of(dependencies).get_measures(experiences, None)
    assert measures_without_results.grad_mean == pytest.approx(0.0)
    assert measures_without_results.grad_mean_clipped == pytest.approx(0.0)


def test_grad_mean_is_nonzero_and_matches_its_clipped_counterpart_when_results_given(dependencies):
    """When msrs IS available, grad_mean must reflect the real (clipped)
    gradient * advantage -- contrasted directly against the
    results=None case above. Per ch11-analysis.md section 2,
    grad_mean_clipped is populated with the SAME value as grad_mean here
    (both derived from the clipped gradient) -- not a bug to "fix"."""
    experiences, results = _one_step_episode(dependencies, action=0.5)

    measures = ProgressMeasuresFactory.of(dependencies).get_measures(experiences, results)
    assert abs(measures.grad_mean) > 1e-9
    assert measures.grad_mean == pytest.approx(measures.grad_mean_clipped)


def test_std_actor_is_positive(dependencies):
    experiences, results = _one_step_episode(dependencies, action=0.0)
    measures = ProgressMeasuresFactory.of(dependencies).get_measures(experiences, results)
    assert measures.std_actor > 0.0
