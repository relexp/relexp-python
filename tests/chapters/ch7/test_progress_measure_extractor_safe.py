"""Tests for the new ``chapters.ch7.domain.trainer.ProgressMeasureExtractorSafe``.

Java reference: chapters.ch7.domain.trainer.{ProgressMeasureExtractorSafe, EpisodeInfoSafe}
(C:\\JavaCode\\relexp-java\\src\\main\\java\\chapters\\ch7\\domain\\trainer\\).

No dedicated Java test exists for this class in isolation (only exercised
indirectly through the full trainer). Added directly per this agent's
spec ("Add small tests when important behavior is insufficiently
covered... episode reset... value updates") because
``ProgressMeasures.n_memory`` is meant to be read from the safety layer
AT THE MOMENT THIS FUNCTION IS CALLED -- the trainer-level ordering
requirement (n_memory captured AFTER that episode's fail-learner update,
per ch7-analysis.md section 6) depends on this extractor doing nothing
more than a passthrough read of ``safety_layer.memory_size()``, with no
caching/staleness. That trainer-level ordering itself is pinned in
test_trainer_one_step_td_q_learning_with_safety.py; this file pins the
extractor's own arithmetic in isolation.

Expected interface (ch7-analysis.md section 9):

* ``ProgressMeasureExtractorSafe.of() -> ProgressMeasureExtractorSafe``
* ``.get_progress_measures(experiences, safety_layer) -> ProgressMeasures``
  with ``sum_rewards = sum(e.experience_grid.reward() for e in experiences)``,
  ``n_steps = len(experiences)``, ``n_memory = safety_layer.memory_size()``
  (matching ``EpisodeInfoSafe.sumRewards()``/``nSteps()`` plus the fresh
  ``safetyLayer.memorySize()`` read).
"""
import pytest

from src.chapters.ch7.domain.safety_layer.safety_layer import SafetyLayer
from src.chapters.ch7.domain.trainer.experience_grid_corrected_action import ExperienceGridCorrectedAction
from src.chapters.ch7.domain.trainer.progress_measure_extractor_safe import ProgressMeasureExtractorSafe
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


def _experience(reward: float) -> ExperienceGridCorrectedAction:
    sr = StepReturnGrid.of_not_terminal(StateGrid.of(1, 0), reward)
    eg = ExperienceGrid.of_sars(StateGrid.of(0, 0), ActionGrid.E, sr)
    return ExperienceGridCorrectedAction.of(eg, ActionGrid.E)


def test_sum_rewards_totals_the_applied_action_rewards(safety_layer):
    experiences = [_experience(-1.0), _experience(-1.0), _experience(10.0)]
    extractor = ProgressMeasureExtractorSafe.of()
    pm = extractor.get_progress_measures(experiences, safety_layer)
    assert pm.sum_rewards == pytest.approx(8.0)


def test_n_steps_is_the_number_of_experiences(safety_layer):
    experiences = [_experience(-1.0)] * 5
    extractor = ProgressMeasureExtractorSafe.of()
    pm = extractor.get_progress_measures(experiences, safety_layer)
    assert pm.n_steps == 5


def test_n_memory_reflects_the_safety_layer_at_call_time(safety_layer):
    safety_layer.add(StateActionGrid.of(StateGrid.of(1, 1), ActionGrid.N))
    safety_layer.add(StateActionGrid.of(StateGrid.of(2, 0), ActionGrid.W))
    extractor = ProgressMeasureExtractorSafe.of()
    pm = extractor.get_progress_measures([_experience(0.0)], safety_layer)
    assert pm.n_memory == 2


def test_n_memory_reflects_growth_added_after_the_extractor_was_first_consulted(safety_layer):
    """Nothing in the extractor should cache the memory size -- calling it
    again after the layer has grown must report the new size."""
    extractor = ProgressMeasureExtractorSafe.of()
    pm_before = extractor.get_progress_measures([_experience(0.0)], safety_layer)
    assert pm_before.n_memory == 0

    safety_layer.add(StateActionGrid.of(StateGrid.of(1, 1), ActionGrid.N))
    pm_after = extractor.get_progress_measures([_experience(0.0)], safety_layer)
    assert pm_after.n_memory == 1


def test_empty_episode_yields_zero_sum_rewards_and_zero_steps(safety_layer):
    extractor = ProgressMeasureExtractorSafe.of()
    pm = extractor.get_progress_measures([], safety_layer)
    assert pm.sum_rewards == pytest.approx(0.0)
    assert pm.n_steps == 0
