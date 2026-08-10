"""Tests for the new ``chapters.ch4.domain.agent.AgentSarsaGrid``.

Java reference: chapters.ch4.domain.agent.AgentSarsaGrid
(C:\\JavaCode\\relexp-java\\src\\main\\java\\chapters\\ch4\\domain\\agent\\AgentSarsaGrid.java)

    calculateValueTarget(e):
        Preconditions.checkArgument(e.actionNext().isPresent(), "Action next is not present")
        qNext = memory.read(e.stateNext(), e.actionNext().orElseThrow())
        return ValueCalculator.calculateTargetValue(
            e.isTransitionToTerminal(), e.reward(), qNext, agentParameters.discountFactor())

The defining Sarsa trait (ch4-analysis.md section 6): ON-POLICY --
bootstraps off ``Q(s', a_next)`` where ``a_next`` is the action ACTUALLY
chosen for the next step (carried on the experience itself, built via
``ExperienceGrid.of_sarsa``), NOT the max over next-state actions. No
direct Java test exists for this class in isolation; added per this
agent's spec ("Q-value updates... incorrect max/argmax behavior").

Also pins the documented precondition quirk (verified directly against
AgentSarsaGrid.java): the "action_next must be present" check runs
UNCONDITIONALLY, before the terminal/non-terminal branch -- i.e. even a
TERMINAL experience (whose target discards qNext entirely, since
calculateTargetValue short-circuits to the bare reward) still requires
action_next to be present, or it raises. Building a Sarsa experience via
``ExperienceGrid.of_sars`` (missing action_next) instead of ``of_sarsa``
is a translation bug, not a valid variant, per ch4-analysis.md section 6.
"""
import math

import pytest

from src.chapters.ch4.domain.agent.agent_sarsa_grid import AgentSarsaGrid
from src.core.gridrl.action_grid import ActionGrid
from src.core.gridrl.agent_grid_parameters import AgentGridParameters
from src.core.gridrl.experience_grid import ExperienceGrid
from src.core.gridrl.state_action_grid import StateActionGrid
from src.core.gridrl.state_grid import StateGrid
from src.core.gridrl.step_return_grid import StepReturnGrid


class _FakeInformer:
    def get_valid_actions(self):
        return [ActionGrid.N, ActionGrid.E, ActionGrid.S, ActionGrid.W]


def _params(discount_factor=1.0, default_value=0.0, td_max=math.inf):
    return AgentGridParameters(
        environment_name="Fake", default_value_state_action=default_value,
        discount_factor=discount_factor, td_max=td_max,
    )


@pytest.fixture
def informer():
    return _FakeInformer()


def test_calculate_value_target_raises_when_action_next_is_missing(informer):
    agent = AgentSarsaGrid.of(_params(), informer)
    sr = StepReturnGrid.of_not_terminal(StateGrid.of(1, 0), reward=-1.0)
    e = ExperienceGrid.of_sars(StateGrid.of(0, 0), ActionGrid.E, sr)  # no action_next!
    with pytest.raises(ValueError):
        agent.calculate_value_target(e)


def test_calculate_value_target_raises_even_for_a_terminal_experience_missing_action_next(informer):
    """Documented Java quirk: the precondition runs BEFORE the
    terminal/non-terminal branch, so it fires even though a terminal
    target would have discarded qNext anyway."""
    agent = AgentSarsaGrid.of(_params(), informer)
    sr = StepReturnGrid.of(StateGrid.of(1, 0), is_fail=False, is_terminal=True, reward=10.0)
    e = ExperienceGrid.of_sars(StateGrid.of(0, 0), ActionGrid.E, sr)
    with pytest.raises(ValueError):
        agent.calculate_value_target(e)


def test_calculate_value_target_terminal_transition_ignores_the_bootstrap(informer):
    agent = AgentSarsaGrid.of(_params(discount_factor=1.0), informer)
    sr = StepReturnGrid.of(StateGrid.of(1, 0), is_fail=False, is_terminal=True, reward=10.0)
    e = ExperienceGrid.of_sarsa(StateGrid.of(0, 0), ActionGrid.E, sr, ActionGrid.N)
    assert agent.calculate_value_target(e) == pytest.approx(10.0)


def test_calculate_value_target_bootstraps_off_the_actually_chosen_next_action_not_the_max():
    """ON-POLICY: pre-seed Q(s', N)=3.0 (the action_next) and Q(s', E)=9.0
    (the max, which Q-Learning would have used) -- Sarsa's target must
    use 3.0, the ACTUAL next action's value."""
    informer = _FakeInformer()
    agent = AgentSarsaGrid.of(_params(discount_factor=1.0), informer)
    agent.memory.write(StateActionGrid.of(StateGrid.of(1, 0), ActionGrid.N), 3.0)
    agent.memory.write(StateActionGrid.of(StateGrid.of(1, 0), ActionGrid.E), 9.0)
    sr = StepReturnGrid.of_not_terminal(StateGrid.of(1, 0), reward=0.0)
    e = ExperienceGrid.of_sarsa(StateGrid.of(0, 0), ActionGrid.W, sr, ActionGrid.N)
    assert agent.calculate_value_target(e) == pytest.approx(3.0)  # NOT 9.0 (the max)


def test_calculate_value_target_discount_scales_only_the_bootstrap_term():
    informer = _FakeInformer()
    agent = AgentSarsaGrid.of(_params(discount_factor=0.5), informer)
    agent.memory.write(StateActionGrid.of(StateGrid.of(1, 0), ActionGrid.N), 10.0)
    sr = StepReturnGrid.of_not_terminal(StateGrid.of(1, 0), reward=2.0)
    e = ExperienceGrid.of_sarsa(StateGrid.of(0, 0), ActionGrid.E, sr, ActionGrid.N)
    assert agent.calculate_value_target(e) == pytest.approx(7.0)  # 2.0 + 0.5*10.0


def test_fit_memory_writes_the_calculated_target_scaled_by_learning_rate():
    informer = _FakeInformer()
    agent = AgentSarsaGrid.of(_params(discount_factor=1.0, default_value=0.0), informer)
    sr = StepReturnGrid.of(StateGrid.of(1, 0), is_fail=False, is_terminal=True, reward=10.0)
    e = ExperienceGrid.of_sarsa(StateGrid.of(0, 0), ActionGrid.E, sr, ActionGrid.N)
    agent.fit_memory(e, learning_rate=0.5)
    assert agent.read(StateGrid.of(0, 0), ActionGrid.E) == pytest.approx(5.0)  # 0 + 0.5*(10-0)


def test_choose_action_no_exploration_always_returns_the_greedy_action():
    informer = _FakeInformer()
    agent = AgentSarsaGrid.of(_params(), informer)
    agent.fit_memory(
        ExperienceGrid.of_sarsa(
            StateGrid.of(0, 0), ActionGrid.E,
            StepReturnGrid.of(StateGrid.of(1, 0), is_fail=False, is_terminal=True, reward=10.0),
            ActionGrid.E),
        learning_rate=1.0,
    )
    for _ in range(10):
        assert agent.choose_action_no_exploration(StateGrid.of(0, 0)) == ActionGrid.E


def test_agent_parameters_property_returns_the_constructor_argument():
    informer = _FakeInformer()
    params = _params(discount_factor=0.9)
    agent = AgentSarsaGrid.of(params, informer)
    assert agent.agent_parameters == params
