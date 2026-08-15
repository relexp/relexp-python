"""Tests for chapters.ch10.bandit.domain.agent.AgentBandit.

Java reference: chapters.ch10.bandit.domain.agent.AgentBandit
(C:\\JavaCode\\relexp-java\\src\\main\\java\\chapters\\ch10\\bandit\\domain\\agent\\AgentBandit.java),
translated from
C:\\JavaCode\\relexp-java\\src\\test\\java\\chapters\\ch10\\TestAgentBandit.java.

Softmax policy over two memory parameters (z_array); action probabilities
= softmax(z); chooseAction samples U(0,1) against prob(LEFT); updateMemory
adds gradLog * (learningRate * returnAtT) to memory (the discrete-action
policy-gradient rule).

Stochastic behavior (ch10-analysis.md section 6): unseeded uniform
randomness, no seeding anywhere in the Java source. This file preserves
the Java tests' style of statistical assertions over many draws
(N_ITER=100 draws, loose >80/<20 thresholds) rather than introducing a
fixed seed absent from Java.

Assumed module paths:
``src/chapters/ch10/bandit/domain/agent/agent_bandit.py`` -- class
``AgentBandit`` with ``.of(parameters)``, ``.choose_action() ->
ActionBandit``, ``.action_probabilities() -> list[float]`` (index 0 =
prob LEFT, index 1 = prob RIGHT), ``.update_memory(learning_rate,
return_at_t, grad_log)``.
``src/chapters/ch10/bandit/domain/environment/action_bandit.py`` --
``ActionBandit`` enum (``LEFT``, ``RIGHT``), each with an ``.index``
attribute (0/1).
``src/chapters/ch10/factory/factory_agent_parameters_bandit.py`` --
``high_left_probability()``/``equal_probability()``/
``high_right_probability()``.
"""
import pytest

from src.chapters.ch10.bandit.domain.agent.agent_bandit import AgentBandit
from src.chapters.ch10.bandit.domain.environment.action_bandit import ActionBandit
from src.chapters.ch10.factory.factory_agent_parameters_bandit import (
    equal_probability,
    high_left_probability,
    high_right_probability,
)

N_ITER = 100
MANY_ACTIONS = 80
FEW_ACTIONS = 20


@pytest.fixture
def agent_left():
    return AgentBandit.of(high_left_probability())


@pytest.fixture
def agent_equal():
    return AgentBandit.of(equal_probability())


@pytest.fixture
def agent_right():
    return AgentBandit.of(high_right_probability())


def _actions(agent, n=N_ITER):
    return [agent.choose_action() for _ in range(n)]


def _count_left(actions):
    return sum(1 for a in actions if a == ActionBandit.LEFT)


def _count_right(actions):
    return sum(1 for a in actions if a == ActionBandit.RIGHT)


def test_given_left_then_probs_ok(agent_left):
    probs = agent_left.action_probabilities()
    assert probs[0] > 0.5
    assert probs[1] < 0.5


def test_given_left_then_mostly_left_action(agent_left):
    actions = _actions(agent_left)
    assert _count_left(actions) > MANY_ACTIONS
    assert _count_right(actions) < FEW_ACTIONS


def test_given_equal_then_similar(agent_equal):
    actions = _actions(agent_equal)
    assert _count_left(actions) < MANY_ACTIONS
    assert _count_right(actions) > FEW_ACTIONS


def test_given_right_then_mostly_right_action(agent_right):
    actions = _actions(agent_right)
    assert _count_left(actions) < FEW_ACTIONS
    assert _count_right(actions) > MANY_ACTIONS


def test_when_updating_memory_then_correct(agent_left):
    agent_left.update_memory(1, 100, [-1.0, 1.0])
    actions = _actions(agent_left)
    assert _count_left(actions) < FEW_ACTIONS


def test_action_probabilities_sum_to_one(agent_equal):
    """Additional: the softmax policy's probabilities must always be a
    valid distribution over the two actions."""
    probs = agent_equal.action_probabilities()
    assert sum(probs) == pytest.approx(1.0, rel=1e-9)


def test_equal_probability_agent_starts_at_fifty_fifty(agent_equal):
    """z=[1,1] -> softmax is exactly [0.5, 0.5]; pins the initial-state
    fixture used throughout the bandit tests/runner."""
    probs = agent_equal.action_probabilities()
    assert probs[0] == pytest.approx(0.5)
    assert probs[1] == pytest.approx(0.5)


def test_update_memory_does_not_change_action_probabilities_when_return_is_zero():
    """RL correctness: a zero return must not move the policy at all
    (G(t)=0 -> the whole update term theta += alpha*G*gradLog vanishes)."""
    agent = AgentBandit.of(equal_probability())
    before = agent.action_probabilities()
    agent.update_memory(0.5, 0.0, [0.5, -0.5])
    after = agent.action_probabilities()
    assert after[0] == pytest.approx(before[0])
    assert after[1] == pytest.approx(before[1])
