"""Tests for the new ``chapters.ch7.domain.fail_learner`` module.

Java reference: chapters.ch7.domain.fail_learner.{FailLearnerI, FailLearnerActive,
FailLearnerPassive} (C:\\JavaCode\\relexp-java\\src\\main\\java\\chapters\\ch7\\domain\\fail_learner\\),
translated from TestFailLearner.java
(C:\\JavaCode\\relexp-java\\src\\test\\java\\chapters\\ch7\\TestFailLearner.java).

Per ch7-analysis.md section 4 ("Missing" list) and CLAUDE.md's guidance to
avoid Java-style single-method interface hierarchies with no Python value,
this test file targets two plain functions rather than a 3-class
hierarchy:

* ``fail_learner_passive(layer, experiences) -> None`` -- no-op.
* ``fail_learner_active(layer, experiences) -> None`` -- for every
  experience whose ``experience_grid.is_transition_to_fail()`` is True,
  adds ``StateActionGrid.of(experience.state(), experience.action_corrected)``
  to the layer.

This is a judgment call (an equally valid alternative is two tiny
callables/classes behind a ``Protocol``); either satisfies these tests as
long as the two names/call signatures above are importable from
``chapters.ch7.domain.fail_learner.fail_learner`` -- see
ch7-test-notes.md for this assumption.

The critical, easy-to-get-backwards behavior (ch7-analysis.md section 6,
point 1): ``fail_learner_active`` must key the new fail entry on the
CORRECTED/applied action, not the agent's original proposal -- a fail
transition is, by definition, the outcome of the action that was actually
applied.
"""
import pytest

from src.chapters.ch7.domain.fail_learner.fail_learner import fail_learner_active, fail_learner_passive
from src.chapters.ch7.domain.safety_layer.safety_layer import SafetyLayer
from src.chapters.ch7.domain.trainer.experience_grid_corrected_action import ExperienceGridCorrectedAction
from src.chapters.ch7.factory.trainer_dependency_safe_factory import treasure_for_test
from src.core.gridrl.action_grid import ActionGrid
from src.core.gridrl.experience_grid import ExperienceGrid
from src.core.gridrl.state_action_grid import StateActionGrid
from src.core.gridrl.state_grid import StateGrid
from src.core.gridrl.step_return_grid import StepReturnGrid


@pytest.fixture
def safety_layer():
    dependencies = treasure_for_test()
    return SafetyLayer.empty(dependencies)


@pytest.fixture
def mocked_experiences():
    sr_not_fail = StepReturnGrid.of_not_terminal(StateGrid.of(1, 0), 0.0)
    sr_fail = StepReturnGrid.of_terminal_fail(StateGrid.of(1, 0), 0.0)
    ex_0_1 = ExperienceGrid.of_sars(StateGrid.of(0, 1), ActionGrid.E, sr_not_fail)
    ex_1_1 = ExperienceGrid.of_sars(StateGrid.of(1, 1), ActionGrid.E, sr_not_fail)
    e_11_fail = ExperienceGrid.of_sars(StateGrid.of(1, 1), ActionGrid.N, sr_fail)  # fail experience!
    return [
        ExperienceGridCorrectedAction.of(ex_0_1, ActionGrid.E),
        ExperienceGridCorrectedAction.of(ex_1_1, ActionGrid.E),
        ExperienceGridCorrectedAction.of(e_11_fail, ActionGrid.N),
    ]


def test_a_non_trained_layer_starts_empty(safety_layer):
    assert safety_layer.memory_size() == 0


def test_passive_learner_leaves_the_layer_empty(safety_layer, mocked_experiences):
    fail_learner_passive(safety_layer, mocked_experiences)
    assert safety_layer.memory_size() == 0


def test_active_learner_grows_the_layer_from_the_one_fail_experience(safety_layer, mocked_experiences):
    fail_learner_active(safety_layer, mocked_experiences)
    assert safety_layer.memory_size() == 1
    assert safety_layer.fail_memory.contains(StateActionGrid.of(StateGrid.of(1, 1), ActionGrid.N))


def test_active_learner_adds_no_entries_when_no_experience_failed(safety_layer):
    sr_ok = StepReturnGrid.of_not_terminal(StateGrid.of(1, 0), 0.0)
    experiences = [
        ExperienceGridCorrectedAction.of(
            ExperienceGrid.of_sars(StateGrid.of(0, 1), ActionGrid.E, sr_ok), ActionGrid.E),
    ]
    fail_learner_active(safety_layer, experiences)
    assert safety_layer.memory_size() == 0


def test_active_learner_keys_the_new_entry_on_the_corrected_action_not_the_agents_proposal(safety_layer):
    """The single most important, easy-to-get-backwards behavior of this
    module (ch7-analysis.md section 6/10): the agent PROPOSED action N,
    but the safety layer had already substituted E, and stepping the
    environment with the CORRECTED action E is what failed -- the layer
    must record (state, E), never (state, N)."""
    sr_fail = StepReturnGrid.of_terminal_fail(StateGrid.of(2, 0), 0.0)
    proposed_action = ActionGrid.N
    corrected_action = ActionGrid.E
    experience = ExperienceGridCorrectedAction.of(
        ExperienceGrid.of_sars(StateGrid.of(1, 0), proposed_action, sr_fail), corrected_action)

    fail_learner_active(safety_layer, [experience])

    assert safety_layer.memory_size() == 1
    assert safety_layer.fail_memory.contains(StateActionGrid.of(StateGrid.of(1, 0), corrected_action))
    assert not safety_layer.fail_memory.contains(StateActionGrid.of(StateGrid.of(1, 0), proposed_action))
