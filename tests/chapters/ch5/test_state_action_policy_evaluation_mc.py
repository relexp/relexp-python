"""Direct, deterministic unit tests for
``domain.policy_evaluator.state_action_policy_evaluation_mc.StateActionPolicyEvaluationMc``
-- the state-ACTION-value sibling of ``StatePolicyEvaluationMc``, used by
the dice implementation.

Java reference: chapters.ch5.domain.policy_evaluator.StateActionPolicyEvaluationMc
(C:\\JavaCode\\relexp-java\\src\\main\\java\\chapters\\ch5\\domain\\policy_evaluator\\StateActionPolicyEvaluationMc.java)

No Java test exists for this class (ch5-analysis.md section 7: only
`walk` has Java test coverage). The update algorithm is IDENTICAL in
shape to ``StatePolicyEvaluationMc`` (see
test_state_policy_evaluation_mc.py's exhaustive coverage of the shared
backward-return / first-visit / learning-rate-by-iteration / pre-update
error rules), differing only in which memory is read/written: here it is
keyed by ``(state, action)`` rather than by ``state`` alone. This file
therefore focuses on the ONE thing that is genuinely different --
confirming the evaluator reads and writes ``state_action_memory`` keyed
by the experience's (state, action) pair, not just its state -- plus a
couple of the most safety-critical shared invariants (first-visit,
error-list clearing) re-verified against this sibling class directly,
since a translation could easily implement one evaluator correctly and
copy-paste-diverge on the other.
"""
import pytest

from src.chapters.ch5.domain.environment.environment_mc import (
    ExperienceMc,
    StepReturnMc,
)
from src.chapters.ch5.domain.policy_evaluator.evaluator_dependencies import (
    EvaluatorDependencies,
)
from src.chapters.ch5.domain.policy_evaluator.evaluator_settings import (
    EvaluatorSettings,
)
from src.chapters.ch5.domain.policy_evaluator.state_action_policy_evaluation_mc import (
    StateActionPolicyEvaluationMc,
)


class _FakeStateActionMemory:
    def __init__(self, default=0.0):
        self._map = {}
        self._default = default

    def read(self, state, action):
        return self._map.get((state, action), self._default)

    def write(self, state, action, value):
        self._map[(state, action)] = value

    def is_empty(self):
        return len(self._map) == 0

    def is_present(self, state_action):
        return state_action in self._map

    def size(self):
        return len(self._map)


class _FakeEpisodeGenerator:
    def __init__(self, episodes):
        self._episodes = episodes
        self._i = 0

    def generate(self, state_start):
        episode = self._episodes[self._i % len(self._episodes)]
        self._i += 1
        return episode


class _ConstantStartStateSupplier:
    def environment_name(self):
        return "fake"

    def get_start_state(self):
        return "unused"


def _exp(state, action, reward, is_terminal=False):
    sr = StepReturnMc.of(s_next=state, is_fail=False, is_terminal=is_terminal, reward=reward)
    return ExperienceMc.of(state, action, sr)


def _build_evaluator(episodes, n_iterations, learning_rate_start_end, gamma):
    settings = EvaluatorSettings.of(learning_rate_start_end, gamma, n_iterations)
    dependencies = EvaluatorDependencies(
        start_state_supplier=_ConstantStartStateSupplier(),
        episode_generator=_FakeEpisodeGenerator(episodes),
        state_memory=None,
        state_action_memory=_FakeStateActionMemory(),
        learning_rate=settings.get_decaying_learning_rate(),
        settings=settings,
        error_list=[],
    )
    return StateActionPolicyEvaluationMc.of(dependencies)


def test_update_is_keyed_by_state_and_action_together_not_by_state_alone():
    """Same state "S", two DIFFERENT actions across two episodes --
    each (state, action) pair must be tracked independently. If the
    evaluator mistakenly keyed only on state, the second episode's
    update would overwrite/blend into the first's."""
    ep1 = [_exp("S", "T", reward=6.0, is_terminal=True)]
    ep2 = [_exp("S", "S", reward=2.0, is_terminal=True)]
    evaluator = _build_evaluator([ep1, ep2], n_iterations=2, learning_rate_start_end=(1.0, 1.0), gamma=1.0)
    evaluator.evaluate()
    memory = evaluator.dependencies.state_action_memory
    assert memory.read("S", "T") == pytest.approx(6.0)
    assert memory.read("S", "S") == pytest.approx(2.0)


def test_same_action_different_state_are_tracked_independently():
    ep1 = [_exp("S1", "T", reward=3.0, is_terminal=True)]
    ep2 = [_exp("S2", "T", reward=9.0, is_terminal=True)]
    evaluator = _build_evaluator([ep1, ep2], n_iterations=2, learning_rate_start_end=(1.0, 1.0), gamma=1.0)
    evaluator.evaluate()
    memory = evaluator.dependencies.state_action_memory
    assert memory.read("S1", "T") == pytest.approx(3.0)
    assert memory.read("S2", "T") == pytest.approx(9.0)


def test_backward_discounted_return_is_computed_the_same_way_as_the_state_only_evaluator():
    episode = [
        _exp("A", "act", reward=1.0),
        _exp("B", "act", reward=2.0, is_terminal=True),
    ]
    evaluator = _build_evaluator([episode], n_iterations=1, learning_rate_start_end=(1.0, 1.0), gamma=0.5)
    evaluator.evaluate()
    memory = evaluator.dependencies.state_action_memory
    # i=1 (B, r=2): sum = 0.5*0+2 = 2.0 -> memory[(B,act)]=2.0
    # i=0 (A, r=1): sum = 0.5*2+1 = 2.0 -> memory[(A,act)]=2.0
    assert memory.read("B", "act") == pytest.approx(2.0)
    assert memory.read("A", "act") == pytest.approx(2.0)


def test_only_first_visit_of_a_repeated_state_action_pair_updates_memory():
    episode = [
        _exp("A", "act", reward=1.0),
        _exp("B", "act", reward=2.0),
        _exp("A", "act", reward=3.0, is_terminal=True),
    ]
    evaluator = _build_evaluator([episode], n_iterations=1, learning_rate_start_end=(1.0, 1.0), gamma=1.0)
    evaluator.evaluate()
    memory = evaluator.dependencies.state_action_memory
    # only 2 first-visit updates: (B,act) at i=1, (A,act) at i=0 using the FULL return
    assert len(evaluator.dependencies.error_list) == 2
    assert memory.read("A", "act") == pytest.approx(6.0)  # full return, not the partial 3.0 from i=2


def test_error_list_is_cleared_at_the_start_of_evaluate():
    episode = [_exp("A", "act", reward=1.0, is_terminal=True)]
    evaluator = _build_evaluator([episode], n_iterations=1, learning_rate_start_end=(0.1, 0.1), gamma=1.0)
    evaluator.dependencies.error_list.extend([999.0])
    evaluator.evaluate()
    assert len(evaluator.dependencies.error_list) == 1
    assert 999.0 not in evaluator.dependencies.error_list
