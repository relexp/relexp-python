"""Tests for ``implem.dice.policy_dice.PolicyDice``.

Java reference: chapters.ch5.implem.dice.PolicyDice
(C:\\JavaCode\\relexp-java\\src\\main\\java\\chapters\\ch5\\implem\\dice\\PolicyDice.java)

No Java test exists; added per this agent's spec and explicitly
recommended by ch5-analysis.md section 10 ("a Python test could directly
unit-test PolicyDice's branch logic at a smaller probRandomAction to at
least pin the mechanism"). Java:

    chooseAction(state):
        isRandomAction() ? ActionDice.random() : getBestActionDice(state)
    isRandomAction(): Math.random() < settings.probRandomAction()
    getBestActionDice(state):
        valueThrow = memory.read(state, T); valueStop = memory.read(state, S)
        return valueThrow > valueStop ? T : S     # ties go to S (> is false on a tie)

DOCUMENTED QUIRK (ch5-analysis.md section 6/10): the actual shipped
``DiceDependenciesFactory`` uses ``probRandomAction=1.0``. Since
``Math.random()`` (and Python's ``random.random()``) draw from
``[0, 1)``, the comparison ``draw < 1.0`` is ALWAYS true, so the greedy
branch (``getBestActionDice``) is effectively UNREACHABLE in the shipped
runner -- ``RunnerPolicyEvaluationDice`` evaluates a fully random T/S
policy in practice, not a genuinely epsilon-greedy one, despite this
class's structure. This file pins the MECHANISM (both branches, at
probabilities that make each one exercised) rather than the runner's
specific (degenerate) configuration -- see test_environment_dice.py-
adjacent factory/runner tests for the actual shipped behavior.
"""
from src.chapters.ch5.domain.policy_evaluator.evaluator_settings import (
    EvaluatorSettings,
)
from src.chapters.ch5.implem.dice.action_dice import ActionDice
from src.chapters.ch5.implem.dice.policy_dice import PolicyDice
from src.chapters.ch5.implem.dice.state_action_memory_dice import (
    StateActionMemoryDice,
)
from src.chapters.ch5.implem.dice.state_dice import StateDice


def _settings(prob_random_action):
    return EvaluatorSettings.of_random_action_also(
        (0.1, 0.01), gamma=1.0, n_iterations=10, prob_random_action=prob_random_action
    )


def test_prob_zero_always_uses_the_greedy_branch_and_picks_the_higher_value():
    memory = StateActionMemoryDice.create()
    state = StateDice.of(3, 0)
    memory.write(state, ActionDice.T, 10.0)
    memory.write(state, ActionDice.S, 1.0)
    policy = PolicyDice.of(memory, _settings(0.0))
    for _ in range(50):
        assert policy.choose_action(state) == ActionDice.T


def test_prob_zero_greedy_branch_breaks_ties_in_favor_of_stop():
    """Java: `valueThrow > valueStop` is false on an EXACT tie, so S
    wins -- pins the tie-break direction exactly."""
    memory = StateActionMemoryDice.create()
    state = StateDice.of(3, 0)
    memory.write(state, ActionDice.T, 5.0)
    memory.write(state, ActionDice.S, 5.0)
    policy = PolicyDice.of(memory, _settings(0.0))
    for _ in range(50):
        assert policy.choose_action(state) == ActionDice.S


def test_prob_one_always_uses_the_random_branch_even_when_greedy_would_disagree():
    """Sets up a memory where the greedy branch would ALWAYS pick T
    (T=100 far above S=-100); with prob_random_action=1.0, the policy
    must still draw S at least once over many draws -- proving the
    random branch, not the greedy one, is actually driving the choice."""
    memory = StateActionMemoryDice.create()
    state = StateDice.of(3, 0)
    memory.write(state, ActionDice.T, 100.0)
    memory.write(state, ActionDice.S, -100.0)
    policy = PolicyDice.of(memory, _settings(1.0))
    draws = {policy.choose_action(state) for _ in range(200)}
    assert draws == {ActionDice.T, ActionDice.S}
