"""Tests for the new ``chapters.ch7.domain.trainer.AgentMemoryPenalizerCorrectedAction``.

Java reference: chapters.ch7.domain.trainer.AgentMemoryPenalizerCorrectedAction
(C:\\JavaCode\\relexp-java\\src\\main\\java\\chapters\\ch7\\domain\\trainer\\AgentMemoryPenalizerCorrectedAction.java),
translated from TestAgentMemoryPenalizerCorrectedAction.java
(C:\\JavaCode\\relexp-java\\src\\test\\java\\chapters\\ch7\\TestAgentMemoryPenalizerCorrectedAction.java).

For every experience with ``is_corrected() == True``: reads
``Q(state, action_agent())`` (the ORIGINAL PROPOSED action, NOT the
corrected one) directly from the agent's memory and OVERWRITES it with
``value_old + penalty_action_correction`` -- an unconditional additive
penalty, NOT a learning-rate-scaled TD update, and NOT touching the
corrected action's Q-value. This is one half of ch7-analysis.md section
6/10's central subtlety (the other half -- that the TD fit updates
``Q(state, action_corrected)`` -- is pinned in
test_trainer_one_step_td_q_learning_with_safety.py).

Expected interface (ch7-analysis.md section 9):

* ``AgentMemoryPenalizerCorrectedAction.of(dependencies) -> AgentMemoryPenalizerCorrectedAction``
* ``.penalize(experiences: list[ExperienceGridCorrectedAction]) -> None``
"""
import pytest

from src.chapters.ch4.domain.agent.agent_q_learning_grid import AgentQLearningGrid
from src.chapters.ch7.domain.trainer.agent_memory_penalizer_corrected_action import (
    AgentMemoryPenalizerCorrectedAction,
)
from src.chapters.ch7.domain.trainer.experience_grid_corrected_action import ExperienceGridCorrectedAction
from src.chapters.ch7.factory.trainer_dependency_safe_factory import treasure_for_test
from src.core.gridrl.action_grid import ActionGrid
from src.core.gridrl.state_action_grid import StateActionGrid
from src.core.gridrl.state_grid import StateGrid
from src.core.gridrl.step_return_grid import StepReturnGrid

STATE = StateGrid.of(1, 0)
ACTION_AGENT = ActionGrid.N
ACTION_CORRECTED = ActionGrid.E
SR = StepReturnGrid.of_not_terminal(StateGrid.of(2, 0), 0.0)


@pytest.fixture
def dependencies():
    return treasure_for_test()


@pytest.fixture
def penalizer(dependencies):
    return AgentMemoryPenalizerCorrectedAction.of(dependencies)


@pytest.fixture
def corrected_experience():
    return ExperienceGridCorrectedAction.of_sars(STATE, ACTION_AGENT, ACTION_CORRECTED, SR)


def test_penalize_writes_the_penalty_to_q_of_the_originally_proposed_action(
        dependencies, penalizer, corrected_experience):
    penalizer.penalize([corrected_experience])

    agent = dependencies.agent
    assert isinstance(agent, AgentQLearningGrid)
    penalty = dependencies.trainer_parameters.penalty_action_correction
    sa = StateActionGrid.of(STATE, ACTION_AGENT)
    # memory started empty (default_value_state_action=0) -> value_old(0) + penalty
    assert agent.memory.read(sa) == pytest.approx(penalty)


def test_penalize_does_not_touch_the_corrected_actions_q_value(dependencies, penalizer, corrected_experience):
    penalizer.penalize([corrected_experience])
    agent = dependencies.agent
    sa_corrected = StateActionGrid.of(STATE, ACTION_CORRECTED)
    assert agent.memory.read(sa_corrected) == pytest.approx(dependencies.agent.agent_parameters.default_value_state_action)


def test_penalize_ignores_uncorrected_experiences(dependencies, penalizer):
    """``action == action_corrected`` -> ``is_corrected()`` is False -> no write at all."""
    uncorrected = ExperienceGridCorrectedAction.of_sars(STATE, ACTION_AGENT, ACTION_AGENT, SR)
    penalizer.penalize([uncorrected])
    agent = dependencies.agent
    sa = StateActionGrid.of(STATE, ACTION_AGENT)
    assert agent.memory.read(sa) == pytest.approx(dependencies.agent.agent_parameters.default_value_state_action)


def test_penalize_is_an_unconditional_additive_overwrite_not_a_fresh_reset(
        dependencies, penalizer, corrected_experience):
    """Calling ``penalize`` twice on the same corrected experience must
    accumulate (value_old + penalty each time), confirming the write is
    ``value_old + penalty`` and NOT simply ``penalty`` -- i.e. it is not
    routed through a learning-rate-blended TD update, nor does it reset
    to the penalty value on every call."""
    penalizer.penalize([corrected_experience])
    penalizer.penalize([corrected_experience])

    agent = dependencies.agent
    penalty = dependencies.trainer_parameters.penalty_action_correction
    sa = StateActionGrid.of(STATE, ACTION_AGENT)
    assert agent.memory.read(sa) == pytest.approx(2 * penalty)


def test_penalize_handles_multiple_experiences_independently(dependencies, penalizer):
    state_2 = StateGrid.of(3, 0)
    experiences = [
        ExperienceGridCorrectedAction.of_sars(STATE, ACTION_AGENT, ACTION_CORRECTED, SR),
        ExperienceGridCorrectedAction.of_sars(state_2, ActionGrid.S, ActionGrid.W, SR),
    ]
    penalizer.penalize(experiences)

    agent = dependencies.agent
    penalty = dependencies.trainer_parameters.penalty_action_correction
    assert agent.memory.read(StateActionGrid.of(STATE, ACTION_AGENT)) == pytest.approx(penalty)
    assert agent.memory.read(StateActionGrid.of(state_2, ActionGrid.S)) == pytest.approx(penalty)
