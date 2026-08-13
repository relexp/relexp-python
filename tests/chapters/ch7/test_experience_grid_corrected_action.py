"""Tests for the new ``chapters.ch7.domain.trainer.ExperienceGridCorrectedAction``.

Java reference: chapters.ch7.domain.trainer.ExperienceGridCorrectedAction
(C:\\JavaCode\\relexp-java\\src\\main\\java\\chapters\\ch7\\domain\\trainer\\ExperienceGridCorrectedAction.java),
translated from TestExperienceGridCorrectedAction.java
(C:\\JavaCode\\relexp-java\\src\\test\\java\\chapters\\ch7\\TestExperienceGridCorrectedAction.java).

Pairs a normal ``ExperienceGrid`` (whose ``.action`` is the agent's
ORIGINAL PROPOSED action, but whose ``.step_return`` came from stepping
the environment with the CORRECTED action) with ``action_corrected``.

Expected interface (ch7-analysis.md section 9):

* ``ExperienceGridCorrectedAction.of(experience_grid, action_corrected) -> ExperienceGridCorrectedAction``
* ``ExperienceGridCorrectedAction.of_sars(state, action, action_corrected, sr) -> ExperienceGridCorrectedAction``
* ``.is_corrected() -> bool`` -- True iff ``action_corrected != experience_grid.action``
* ``.action_agent() -> ActionGrid`` -- convenience passthrough for ``experience_grid.action``
* ``.state() -> StateGrid`` -- convenience passthrough for ``experience_grid.state``
* ``.step_return() -> StepReturnGrid`` -- convenience passthrough for ``experience_grid.step_return``
"""
from src.chapters.ch7.domain.trainer.experience_grid_corrected_action import ExperienceGridCorrectedAction
from src.core.gridrl.action_grid import ActionGrid
from src.core.gridrl.experience_grid import ExperienceGrid
from src.core.gridrl.state_grid import StateGrid
from src.core.gridrl.step_return_grid import StepReturnGrid

STATE = StateGrid.of(0, 0)
ACTION = ActionGrid.E
ACTION_CORRECTED = ActionGrid.W
SR = StepReturnGrid.of_not_terminal(StateGrid.of(1, 0), 0.0)


def test_of_sars_round_trips_action_agent_and_action_corrected():
    experience = ExperienceGridCorrectedAction.of_sars(STATE, ACTION, ACTION_CORRECTED, SR)
    assert experience.action_agent() == ACTION
    assert experience.action_corrected == ACTION_CORRECTED


def test_is_corrected_true_when_the_two_actions_differ():
    experience = ExperienceGridCorrectedAction.of_sars(STATE, ACTION, ACTION_CORRECTED, SR)
    assert experience.is_corrected() is True


def test_is_corrected_false_when_the_two_actions_are_the_same():
    experience = ExperienceGridCorrectedAction.of_sars(STATE, ACTION, ACTION, SR)
    assert experience.is_corrected() is False


def test_state_and_step_return_passthrough_the_underlying_experience_grid():
    experience = ExperienceGridCorrectedAction.of_sars(STATE, ACTION, ACTION_CORRECTED, SR)
    assert experience.state() == STATE
    assert experience.step_return() == SR


def test_of_wraps_an_existing_experience_grid_directly():
    eg = ExperienceGrid.of_sars(STATE, ACTION, SR)
    experience = ExperienceGridCorrectedAction.of(eg, ACTION_CORRECTED)
    assert experience.experience_grid is eg
    assert experience.action_corrected == ACTION_CORRECTED
    assert experience.action_agent() == ACTION
