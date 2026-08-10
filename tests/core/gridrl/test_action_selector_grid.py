"""Tests for the new ``core.gridrl.ActionSelectorGrid``.

Java reference: core.gridrl.ActionSelectorGrid
(C:\\JavaCode\\relexp-java\\src\\main\\java\\core\\gridrl\\ActionSelectorGrid.java)

    chooseActionEpsilonGreedy(state, probRandom, memory):
        return (random() < probRandom) ? randomValidAction() : argmaxValidAction(state, memory)

``argmaxValidAction`` picks the FIRST valid action (in
``informer.getValidActions()`` iteration order) whose value equals
``memory.getValueOfBestAction(state)`` -- i.e. ties are broken by the
informer's declared action order, not randomly.

No direct Java test exists; added per this agent's spec ("action
selection... incorrect max/argmax behavior"). This is the exact
epsilon-greedy mechanism both ``AgentQLearningGrid`` and
``AgentSarsaGrid`` delegate to (chooseAction/chooseActionNoExploration),
so correctness here is load-bearing for both agents' behavior policy.

Tests avoid asserting on the *exact* draw for the exploring branch
(unseeded ``random()``, consistent with this codebase's established
convention for unseeded production randomness -- see
ch3-analysis.md/test_start_state_suppliers.py) and instead pin: (a) the
prob_random=0 boundary always uses the argmax branch, (b) the
prob_random=1 boundary always uses the random branch, (c) argmax tie
resolution follows the informer's valid-action order, (d) statistically,
both branches are reachable at an intermediate prob_random.
"""
import pytest

from src.core.gridrl.action_grid import ActionGrid
from src.core.gridrl.action_selector_grid import ActionSelectorGrid
from src.core.gridrl.agent_grid_parameters import AgentGridParameters
from src.core.gridrl.state_action_grid import StateActionGrid
from src.core.gridrl.state_action_memory_grid import StateActionMemoryGrid
from src.core.gridrl.state_grid import StateGrid

import math


class _FakeInformer:
    """Valid actions deliberately ordered S, N, E to make tie-breaking
    order-sensitive rather than accidentally matching enum-declaration
    order (N, E, S, W)."""

    def get_valid_actions(self):
        return [ActionGrid.S, ActionGrid.N, ActionGrid.E]


@pytest.fixture
def informer():
    return _FakeInformer()


@pytest.fixture
def memory(informer):
    params = AgentGridParameters(
        environment_name="Fake", default_value_state_action=0.0,
        discount_factor=1.0, td_max=math.inf,
    )
    return StateActionMemoryGrid.of(params, informer)


def test_zero_prob_random_always_chooses_the_max_value_action(informer, memory):
    memory.write(StateActionGrid.of(StateGrid.of(0, 0), ActionGrid.E), 9.0)
    selector = ActionSelectorGrid.of(informer)
    for _ in range(20):
        assert selector.choose_action_epsilon_greedy(StateGrid.of(0, 0), 0.0, memory) == ActionGrid.E


def test_prob_random_equal_one_always_chooses_from_valid_actions_randomly(informer, memory):
    """With prob_random=1 every draw takes the exploring branch; over many
    draws, more than one distinct valid action must appear (otherwise the
    selector degenerated to always picking the same one, e.g. an
    off-by-one that always draws index 0)."""
    memory.write(StateActionGrid.of(StateGrid.of(0, 0), ActionGrid.E), 9.0)  # would dominate argmax
    selector = ActionSelectorGrid.of(informer)
    draws = {selector.choose_action_epsilon_greedy(StateGrid.of(0, 0), 1.0, memory) for _ in range(200)}
    assert draws <= {ActionGrid.S, ActionGrid.N, ActionGrid.E}
    assert len(draws) > 1


def test_random_draws_never_pick_an_invalid_action(informer, memory):
    selector = ActionSelectorGrid.of(informer)
    for _ in range(200):
        action = selector.choose_action_epsilon_greedy(StateGrid.of(0, 0), 1.0, memory)
        assert action in {ActionGrid.S, ActionGrid.N, ActionGrid.E}
        assert action != ActionGrid.W  # not a valid action for this fake informer


def test_argmax_tie_is_broken_by_the_informer_valid_action_order():
    """All three valid actions tie at the default value (0.0) -> the FIRST
    one in get_valid_actions() order (S, N, E) must win, not e.g.
    dict-iteration order or enum-declaration order (N, E, S, W)."""
    informer = _FakeInformer()
    params = AgentGridParameters(
        environment_name="Fake", default_value_state_action=0.0,
        discount_factor=1.0, td_max=math.inf,
    )
    memory = StateActionMemoryGrid.of(params, informer)
    selector = ActionSelectorGrid.of(informer)
    assert selector.choose_action_epsilon_greedy(StateGrid.of(0, 0), 0.0, memory) == ActionGrid.S


def test_intermediate_prob_random_reaches_both_branches(informer, memory):
    memory.write(StateActionGrid.of(StateGrid.of(0, 0), ActionGrid.E), 9.0)
    selector = ActionSelectorGrid.of(informer)
    draws = {selector.choose_action_epsilon_greedy(StateGrid.of(0, 0), 0.5, memory) for _ in range(300)}
    assert ActionGrid.E in draws  # the greedy pick must show up
    assert len(draws) > 1  # and at least one exploring draw must show up too
