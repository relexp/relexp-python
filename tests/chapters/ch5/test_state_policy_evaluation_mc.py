"""Direct, deterministic unit tests for the core first-visit Monte Carlo
update algorithm: ``domain.policy_evaluator.state_policy_evaluation_mc.StatePolicyEvaluationMc``.

Java reference: chapters.ch5.domain.policy_evaluator.StatePolicyEvaluationMc
(C:\\JavaCode\\relexp-java\\src\\main\\java\\chapters\\ch5\\domain\\policy_evaluator\\StatePolicyEvaluationMc.java)

Only ``TestPolicyEvaluationWalk.java`` exercises this class in Java, and
only end-to-end through the real (unseeded, random-policy) Walk
environment with a tolerance-based convergence assertion (see
test_policy_evaluation_walk.py, which translates that test literally).
That test alone cannot pin the exact update-ordering rules this agent's
spec calls out as common translation bugs, so this file adds fully
deterministic, hand-calculated tests using fake
environment-independent test doubles (a fake ``episode_generator`` that
returns pre-built episodes, matching this codebase's established
pattern from tests/chapters/ch3/test_policy_evaluator_splitting_path.py's
``_ConstantStartStateSupplier``). States/actions are plain strings here
-- StateMcI/ActionMcI are duck-typed (ch5-analysis.md section 2), so no
concrete Walk/Dice/Splitting type is needed to pin this domain-level
algorithm in isolation.

Per-episode algorithm being pinned (ch5-analysis.md section 6), walking
the episode BACKWARDS (i = len-1 .. 0):

    sum_rewards = gamma * sum_rewards + exp.step_return.reward   # discounted return-to-go
    if is_first_visit(exp.state, i, experiences):
        value_old = state_memory.read(exp.state)
        lr = learning_rate.calc_out(iteration_index)              # indexed by EPISODE/iteration, not step
        state_memory.write(exp.state, value_old + lr * (sum_rewards - value_old))
        error_list.append(abs(sum_rewards - value_old))            # PRE-update error (uses value_old,
                                                                     # captured BEFORE the write -- see note below)

IMPORTANT DISCREPANCY WITH ch5-analysis.md, flagged here and in
ch5-test-notes.md per CLAUDE.md's "if documentation and code disagree,
report the inconsistency": section 6 of the analysis claims the recorded
error is "the pre-update TD-style error... same convention already used
by chapter 3's PolicyEvaluatorSplittingPath.fit". Reading BOTH Java
sources directly shows the opposite is true for chapter 3: ch3's
``PolicyEvaluatorSplittingPath.evaluate`` computes
``errorList.add(Math.abs(valueTar - d.memory().read(state)))`` -- i.e.
it RE-READS memory AFTER ``memory().fit(...)`` has already written the
new value, giving the POST-update residual
``(valueTar-valOld)*(1-lr)`` (confirmed by
tests/chapters/ch3/test_policy_evaluator_splitting_path.py's own
``test_error_list_records_the_post_update_residual_not_the_pre_update_td_error``).
Chapter 5's ``StatePolicyEvaluationMc``, by contrast, captures the OLD
value into a local variable BEFORE calling ``write``, and uses that same
local variable (not a fresh memory read) when appending to error_list --
so ch5's error really is the PRE-update TD error ``target - value_old``,
which is a DIFFERENT formula from ch3's, not "the same convention". The
tests below pin ch5's actual (pre-update) behavior, verified directly
against the Java source; this note exists so a later stage does not
"fix" ch5 to match ch3's post-update formula on the mistaken belief they
were always meant to match.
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
from src.chapters.ch5.domain.policy_evaluator.state_policy_evaluation_mc import (
    StatePolicyEvaluationMc,
)
from src.core.gadget.math.logarithmic_decay import LogarithmicDecay


class _FakeStateMemory:
    def __init__(self, default=0.0):
        self._map = {}
        self._default = default

    def read(self, state):
        return self._map.get(state, self._default)

    def write(self, state, value):
        self._map[state] = value

    def is_empty(self):
        return len(self._map) == 0

    def is_present(self, state):
        return state in self._map

    def size(self):
        return len(self._map)


class _FakeEpisodeGenerator:
    """Returns pre-built episodes in sequence, one per call, ignoring the
    supplied start state -- gives full, exact control over what each
    "episode" of the evaluate() loop sees, without needing a real
    environment/policy pair."""

    def __init__(self, episodes):
        self._episodes = episodes
        self._i = 0

    def generate(self, state_start):
        episode = self._episodes[self._i % len(self._episodes)]
        self._i += 1
        return episode


class _ConstantStartStateSupplier:
    def __init__(self, state="unused"):
        self._state = state

    def environment_name(self):
        return "fake"

    def get_start_state(self):
        return self._state


def _exp(state, reward, is_terminal=False, action="a"):
    sr = StepReturnMc.of(s_next=state, is_fail=False, is_terminal=is_terminal, reward=reward)
    return ExperienceMc.of(state, action, sr)


def _build_evaluator(episodes, n_iterations, learning_rate_start_end, gamma):
    settings = EvaluatorSettings.of(learning_rate_start_end, gamma, n_iterations)
    dependencies = EvaluatorDependencies(
        start_state_supplier=_ConstantStartStateSupplier(),
        episode_generator=_FakeEpisodeGenerator(episodes),
        state_memory=_FakeStateMemory(),
        state_action_memory=None,
        learning_rate=settings.get_decaying_learning_rate(),
        settings=settings,
        error_list=[],
    )
    return StatePolicyEvaluationMc.of(dependencies)


def test_single_step_episode_updates_toward_the_terminal_reward():
    episode = [_exp("A", reward=1.0, is_terminal=True)]
    evaluator = _build_evaluator([episode], n_iterations=1, learning_rate_start_end=(0.5, 0.5), gamma=1.0)
    evaluator.evaluate()
    memory = evaluator.dependencies.state_memory
    # old=0 (default), target=1.0, lr=0.5 -> new = 0 + 0.5*(1.0-0) = 0.5
    assert memory.read("A") == pytest.approx(0.5)
    assert evaluator.dependencies.error_list == pytest.approx([1.0])


def test_backward_walk_accumulates_the_discounted_return_correctly():
    """Three-step episode A->B->C, all distinct states (first-visit is
    trivially true everywhere). gamma=0.5, lr=1.0 (so each write becomes
    exactly its target, making the whole backward-return chain directly
    observable in the final memory contents).

    Hand-calculated backward walk (i=2..0):
        i=2 (C, r=3): sum = 0.5*0 + 3   = 3.0   -> memory[C] = 3.0
        i=1 (B, r=2): sum = 0.5*3 + 2   = 3.5   -> memory[B] = 3.5
        i=0 (A, r=1): sum = 0.5*3.5 + 1 = 2.75  -> memory[A] = 2.75

    A translation that applied gamma to the CURRENT reward instead of the
    accumulated future return (e.g. ``reward*gamma + sum_rewards``, which
    is arithmetically identical here since it's just `a*b+c` -- so this
    specific test doesn't distinguish operand order) or that reset
    sum_rewards between backward steps within the SAME episode would
    produce a different chain; the exact per-state values below pin the
    correct chain.
    """
    episode = [
        _exp("A", reward=1.0),
        _exp("B", reward=2.0),
        _exp("C", reward=3.0, is_terminal=True),
    ]
    evaluator = _build_evaluator([episode], n_iterations=1, learning_rate_start_end=(1.0, 1.0), gamma=0.5)
    evaluator.evaluate()
    memory = evaluator.dependencies.state_memory
    assert memory.read("C") == pytest.approx(3.0)
    assert memory.read("B") == pytest.approx(3.5)
    assert memory.read("A") == pytest.approx(2.75)
    # updates happen in backward order: C first, then B, then A
    assert evaluator.dependencies.error_list == pytest.approx([3.0, 3.5, 2.75])


def test_sum_rewards_resets_between_episodes_and_does_not_leak_across_evaluate_calls():
    """A buggy translation that hoists the running discounted-return
    accumulator to an instance/field variable (instead of a fresh local
    initialized to 0 at the start of each episode's backward walk) would
    let episode 2's return calculation start from episode 1's leftover
    total. Episode 1: single experience "X", reward=5.0. Episode 2:
    single experience "Y", reward=1.0. gamma=1.0, lr=1.0 (write==target).
    Correct: memory[Y] == 1.0. Leaked (buggy): memory[Y] == 5*1+1 == 6.0.
    """
    episode1 = [_exp("X", reward=5.0, is_terminal=True)]
    episode2 = [_exp("Y", reward=1.0, is_terminal=True)]
    evaluator = _build_evaluator(
        [episode1, episode2], n_iterations=2, learning_rate_start_end=(1.0, 1.0), gamma=1.0
    )
    evaluator.evaluate()
    memory = evaluator.dependencies.state_memory
    assert memory.read("Y") == pytest.approx(1.0)


def test_only_the_first_visit_of_a_repeated_state_updates_memory_using_the_full_return():
    """Episode: A (r=1) -> B (r=2) -> A again (r=3, terminal). A occurs
    at index 0 and index 2; only index 0 is the first visit, so only ONE
    update to A's memory should occur (not two, which every-visit MC
    would do), and it must use the FULL discounted return accumulated
    from the true first occurrence onward -- not the partial return
    computed when A was encountered again at index 2.

    gamma=1.0, lr=1.0:
        i=2 (A, r=3): sum = 0+3 = 3.0.  first_visit(A, i=2) is FALSE (A's
                      earliest index is 0) -> NO memory write, NO error entry.
        i=1 (B, r=2): sum = 3+2 = 5.0.  first_visit(B, i=1) True -> memory[B]=5.0.
        i=0 (A, r=1): sum = 5+1 = 6.0.  first_visit(A, i=0) True -> memory[A]=6.0
                      (the FULL return, not the 3.0 partial return from i=2).
    """
    episode = [
        _exp("A", reward=1.0),
        _exp("B", reward=2.0),
        _exp("A", reward=3.0, is_terminal=True),
    ]
    evaluator = _build_evaluator([episode], n_iterations=1, learning_rate_start_end=(1.0, 1.0), gamma=1.0)
    evaluator.evaluate()
    memory = evaluator.dependencies.state_memory
    assert memory.read("A") == pytest.approx(6.0)
    assert memory.read("B") == pytest.approx(5.0)
    # only 2 first-visit updates occurred (i=2's revisit of A is skipped)
    assert len(evaluator.dependencies.error_list) == 2
    assert evaluator.dependencies.error_list == pytest.approx([5.0, 6.0])


def test_learning_rate_is_indexed_by_iteration_not_by_per_state_visit_count():
    """Alternates between two distinct states across 3 episodes: S1 (iter
    0), S2 (iter 1), S1 again (iter 2). If the learning rate were (wrongly)
    indexed by a PER-STATE visit counter rather than the outer episode
    index, S1's second update (its 2nd visit, but the 3rd overall
    iteration) would use calc_out(1) instead of the correct calc_out(2) --
    these differ because the schedule genuinely decays (start != end).
    """
    ep_s1_first = [_exp("S1", reward=10.0, is_terminal=True)]
    ep_s2 = [_exp("S2", reward=20.0, is_terminal=True)]
    ep_s1_second = [_exp("S1", reward=10.0, is_terminal=True)]
    evaluator = _build_evaluator(
        [ep_s1_first, ep_s2, ep_s1_second],
        n_iterations=3,
        learning_rate_start_end=(0.9, 0.1),
        gamma=1.0,
    )
    decay = LogarithmicDecay.of(0.9, 0.1, 3)
    lr0, lr2 = decay.calc_out(0), decay.calc_out(2)

    evaluator.evaluate()

    old_after_iter0 = 0.0 + lr0 * (10.0 - 0.0)              # S1's value after its 1st (iter-0) update
    expected_s1_final = old_after_iter0 + lr2 * (10.0 - old_after_iter0)  # must use lr2, NOT lr1
    memory = evaluator.dependencies.state_memory
    assert memory.read("S1") == pytest.approx(expected_s1_final)


def test_error_list_is_cleared_at_the_start_of_evaluate():
    episode = [_exp("A", reward=1.0, is_terminal=True)]
    evaluator = _build_evaluator([episode], n_iterations=1, learning_rate_start_end=(0.1, 0.1), gamma=1.0)
    evaluator.dependencies.error_list.extend([999.0, 999.0])
    evaluator.evaluate()
    assert len(evaluator.dependencies.error_list) == 1
    assert 999.0 not in evaluator.dependencies.error_list


def test_error_list_length_equals_the_number_of_first_visit_updates_not_n_iterations():
    """Each episode here has 2 distinct states -> 2 first-visit updates
    per episode, so with n_iterations=4 the error_list should have length
    8, not 4 -- confirms error_list tracks UPDATES, not outer iterations."""
    episode = [_exp("A", reward=1.0), _exp("B", reward=2.0, is_terminal=True)]
    evaluator = _build_evaluator([episode], n_iterations=4, learning_rate_start_end=(0.1, 0.1), gamma=1.0)
    evaluator.evaluate()
    assert len(evaluator.dependencies.error_list) == 8


def test_error_is_the_pre_update_error_not_the_post_update_residual():
    """See the module docstring's discrepancy note: ch5's error_list
    entry must be ``abs(target - value_BEFORE_the_write)``, not
    ``abs(target - value_AFTER_the_write)`` (which is chapter 3's
    convention, not this class's). With old=0, target=10, lr=0.5:
    pre-update error = |10-0| = 10.0; post-update residual would be
    |10 - 5| = 5.0. These must NOT be equal, and the pinned value must be
    the pre-update one."""
    episode = [_exp("A", reward=10.0, is_terminal=True)]
    evaluator = _build_evaluator([episode], n_iterations=1, learning_rate_start_end=(0.5, 0.5), gamma=1.0)
    evaluator.evaluate()
    assert evaluator.dependencies.error_list[0] == pytest.approx(10.0)
    assert evaluator.dependencies.error_list[0] != pytest.approx(5.0)


def test_terminal_states_reached_via_s_next_are_never_written_to_memory():
    """Terminal states only ever appear as ``step_return.s_next``, never
    as ``experience.state`` (episodes end immediately on reaching one),
    so the evaluator's memory never gets an entry for a terminal state --
    confirmed here since "TERMINAL" (the s_next of the only experience)
    never appears as an `.state` field."""
    episode = [_exp("NON_TERMINAL", reward=1.0, is_terminal=True)]
    evaluator = _build_evaluator([episode], n_iterations=1, learning_rate_start_end=(0.5, 0.5), gamma=1.0)
    evaluator.evaluate()
    memory = evaluator.dependencies.state_memory
    assert memory.is_present("NON_TERMINAL")
    assert memory.size() == 1
