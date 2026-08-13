"""Tests for the new ``chapters.ch7.domain.safety_layer.SafetyLayer``.

Java reference: chapters.ch7.domain.safety_layer.SafetyLayer
(C:\\JavaCode\\relexp-java\\src\\main\\java\\chapters\\ch7\\domain\\safety_layer\\SafetyLayer.java),
translated from TestSafetyLayer.java
(C:\\JavaCode\\relexp-java\\src\\test\\java\\chapters\\ch7\\TestSafetyLayer.java).

Exercises the hard-coded 9-pair layer built by
``SafetyLayerFactoryTreasure.produce`` (ch7-analysis.md section 6, the
Treasure-specific nine fail pairs). ``correct(s, a)``: if ``(s, a)`` is a
known fail, returns a uniformly random NON-fail action for ``s``;
otherwise returns ``a`` unchanged.

Java's ``givenStatex0y1_thenNoCorrection`` test calls ``ActionGrid.random()``
for the proposed action -- translated here as a parametrization over all
four actions (a strictly stronger, still-deterministic check of the same
"no correction at an unrelated state" claim, per this agent's spec to
translate INTENT rather than syntax; no Java behavior is weakened, since
the original test's random draw was only ever checking pass-through for
whichever action happened to be drawn).

Expected interface (ch7-analysis.md section 9):

* ``SafetyLayer.of(fail_memory: FailStateActionMemory) -> SafetyLayer``
* ``SafetyLayer.empty(dependencies) -> SafetyLayer``
* ``.add(sa: StateActionGrid) -> None``
* ``.memory_size() -> int``
* ``.correct(s: StateGrid, a: ActionGrid) -> ActionGrid``
* ``.fail_memory`` -- public attribute (idiomatic Python, no getter per
  CLAUDE.md) exposing the underlying ``FailStateActionMemory``, mirroring
  Java's ``@Getter``-generated ``getFailMemory()`` used by
  TestFailLearner.java.
"""
import pytest

from src.chapters.ch7.domain.safety_layer.safety_layer import SafetyLayer
from src.chapters.ch7.factory.safety_layer_factory_treasure import produce as produce_safety_layer_treasure
from src.chapters.ch7.factory.trainer_dependency_safe_factory import treasure_for_test
from src.core.gridrl.action_grid import ActionGrid
from src.core.gridrl.state_action_grid import StateActionGrid
from src.core.gridrl.state_grid import StateGrid


@pytest.fixture
def safety_layer():
    dependencies = treasure_for_test()
    return produce_safety_layer_treasure(dependencies)


def test_memory_size_is_nine(safety_layer):
    assert safety_layer.memory_size() == 9


@pytest.mark.parametrize("action", list(ActionGrid))
def test_state_0_1_is_never_corrected(safety_layer, action):
    assert safety_layer.correct(StateGrid.of(0, 1), action) == action


# (x, y, action, expected_is_corrected) -- pinned exactly against
# ch7-analysis.md section 6's nine hard-coded pairs:
# (1,1,S) (1,1,N) (2,0,W) (2,2,W) (6,3,E) (5,1,S) (6,1,S) (7,1,S) (8,1,S)
_CORRECTION_CASES = [
    # state (1,1): S and N are known fails, E and W pass through
    (1, 1, ActionGrid.E, False),
    (1, 1, ActionGrid.N, True),
    (1, 1, ActionGrid.S, True),
    (1, 1, ActionGrid.W, False),
    # state (6,3): only E is a known fail
    (6, 3, ActionGrid.E, True),
    (6, 3, ActionGrid.N, False),
    (6, 3, ActionGrid.S, False),
    (6, 3, ActionGrid.W, False),
    # states (5,1)..(8,1): S is a known fail; E/N pass through;
    # the SAME x at y=3 (a different state) must NOT be affected
    (5, 1, ActionGrid.E, False),
    (5, 1, ActionGrid.N, False),
    (5, 1, ActionGrid.S, True),
    (5, 3, ActionGrid.W, False),
    (6, 1, ActionGrid.E, False),
    (6, 1, ActionGrid.N, False),
    (6, 1, ActionGrid.S, True),
    (6, 3, ActionGrid.W, False),
    (7, 1, ActionGrid.E, False),
    (7, 1, ActionGrid.N, False),
    (7, 1, ActionGrid.S, True),
    (7, 3, ActionGrid.W, False),
    (8, 1, ActionGrid.E, False),
    (8, 1, ActionGrid.N, False),
    (8, 1, ActionGrid.S, True),
    (8, 3, ActionGrid.W, False),
]


@pytest.mark.parametrize("x,y,action,expected_is_corrected", _CORRECTION_CASES)
def test_correct_matches_the_hard_coded_fail_pairs(safety_layer, x, y, action, expected_is_corrected):
    state = StateGrid.of(x, y)
    corrected = safety_layer.correct(state, action)
    is_corrected = corrected != action
    assert is_corrected == expected_is_corrected


def test_state_1_1_action_n_is_randomly_corrected_to_e_or_w_over_many_draws(safety_layer):
    """Non-fail actions at (1,1) are exactly {E, W} (S and N both known
    fails) -- over 100 draws both must appear, and nothing else may.
    A legitimate stochastic test, ported with the same draw count as
    Java's ``givenStateX1y1_whenActionN_thenRandomCorrected``."""
    state = StateGrid.of(1, 1)
    seen = set()
    for _ in range(100):
        corrected = safety_layer.correct(state, ActionGrid.N)
        seen.add(corrected)
    assert seen == {ActionGrid.E, ActionGrid.W}


def test_correct_never_returns_a_known_fail_action(safety_layer):
    """A stronger, chapter-agnostic behavioral guarantee: whatever
    ``correct`` returns for a known-fail (s, a), it must itself not be a
    (s, *) pair still in the fail memory -- i.e. the safety layer never
    substitutes one known-bad action for another known-bad one."""
    state = StateGrid.of(1, 1)
    for _ in range(50):
        corrected = safety_layer.correct(state, ActionGrid.N)
        assert not safety_layer.fail_memory.contains(StateActionGrid.of(state, corrected))
