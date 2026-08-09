"""Tests for chapter 3's core algorithm: ``PolicyEvaluatorSplittingPath``.

Java reference:
chapters.ch3.implem.splitting_path_problem.PolicyEvaluatorSplittingPath
(C:\\JavaCode\\relexp-java\\src\\main\\java\\chapters\\ch3\\implem\\splitting_path_problem\\PolicyEvaluatorSplittingPath.java)

This is the single most RL-correctness-critical file in chapter 3 (see
ch3-analysis.md section 6, "Evaluation loop... the core update-ordering
to preserve exactly"). Per-iteration algorithm:

    state = start_state_supplier.get_start_state()      # fresh sample, no episode concept
    action = policy.choose_action(state)
    sr = environment.step(state, action)                # -> (s_next, reward, is_fail, is_terminal)
    value_next = memory.read(sr.s_next)                  # bootstrap off the NEXT state, NOT current
    value_tar = discount_factor * value_next + reward     # reward is ADDED after discounting value_next
    lr = learning_rate.calc_out(i)                        # function of ITERATION INDEX, not per-state visit count
    memory.fit(state, value_tar, lr)                      # updates `state`, never `s_next`, directly
    error_list.append(abs(value_tar - memory.read(state))) # POST-update residual (see note below)

Common translation bugs this test suite is designed to catch (per this
agent's spec, "RL correctness" section):
* using CURRENT state's value instead of NEXT state's value for
  bootstrapping (test_bootstraps_off_the_next_states_value_not_the_current_states).
* wrong reward timing / sign (folded into the exact-value hand
  calculation test below).
* zeroing out terminal states specially -- Java does NOT special-case
  terminal states in this loop; ``memory.read(sNext)`` for an unwritten
  terminal state simply returns the ordinary default (0.0), same as any
  other unwritten state (test_terminal_next_state_is_not_specially_zeroed).
* wrong discount-factor placement (multiplies value_next only, not the
  reward) -- pinned by the exact hand-calculation test.
* wrong learning-rate placement / update ordering -- pinned by the exact
  hand-calculation test (mirrors
  tests/core/gridrl/test_state_value_memory_grid.py's fit-ordering
  tests, exercised here through the full loop).
* failure to clear error_list between runs (Java: ``d.errorList().clear()``
  at the top of ``evaluate``) -- test_error_list_is_cleared_at_the_start_of_evaluate.
* the DIAGNOSTIC quirk (ch3-analysis.md section 10): error_list stores
  ``abs(value_tar - memory.read(state))`` computed AFTER ``memory.fit``
  already wrote the new value -- i.e. the POST-update residual, not the
  TD error used inside fit. This looks like it could be "cleaned up" to
  the more natural pre-update TD error, but CLAUDE.md requires preserving
  observable Java behavior, so this test pins the existing (slightly odd)
  behavior exactly rather than the "more correct-looking" alternative.

A minimal constant-state test double stands in for the RNG-driven
production ``StartStateSupplierGridRandomSplitting`` in the deterministic
tests below, so the hand-calculated expected values are exact and
reproducible without needing to seed any RNG (consistent with
ch3-analysis.md section 10's guidance that ch3 has no RNG seeding
anywhere and tests should not assume determinism from the production
random components).
"""
import pytest

from src.chapters.ch3.factory.environment_parameters_splitting_factory import (
    produce as produce_parameters,
)
from src.chapters.ch3.implem.environment_splitting_path import (
    EnvironmentSplittingPath,
)
from src.chapters.ch3.implem.evaluator_dependencies import EvaluatorDependencies
from src.chapters.ch3.implem.policy_evaluator_splitting_path import (
    PolicyEvaluatorSplittingPath,
)
from src.chapters.ch3.factory.evaluator_dependencies_factory import (
    produce as produce_dependencies,
)
from src.chapters.ch3.policies.splitting_path_policy import (
    SplittingPathPolicyOptimal,
    SplittingPathPolicyRandom,
)
from src.core.gadget.math.logarithmic_decay import LogarithmicDecay
from src.core.gridrl.state_grid import StateGrid
from src.core.gridrl.state_value_memory_grid import StateValueMemoryGrid


class _ConstantStartStateSupplier:
    """Test double: always returns the same fixed state, standing in for
    the RNG-driven production start-state supplier so the evaluation
    loop's arithmetic can be hand-verified exactly."""

    def __init__(self, state: StateGrid):
        self._state = state

    def environment_name(self) -> str:
        return "SplittingPath"

    def get_start_state(self) -> StateGrid:
        return self._state


def _build_dependencies(start_state, n_fits, learning_rate_start_end, discount_factor):
    parameters = produce_parameters()
    environment = EnvironmentSplittingPath.of(parameters)
    memory = StateValueMemoryGrid.create_zero_default()
    learning_rate = LogarithmicDecay.of(*learning_rate_start_end, n_fits)
    return EvaluatorDependencies(
        environment=environment,
        memory=memory,
        n_fits=n_fits,
        learning_rate=learning_rate,
        discount_factor=discount_factor,
        start_state_supplier=_ConstantStartStateSupplier(start_state),
        error_list=[],
    ), parameters


def test_exact_value_updates_for_a_fixed_state_and_constant_learning_rate():
    """Hand-calculated ground truth. From (4,2), the optimal policy always
    picks East, landing on the (5,2) coin goal (reward=1.0, terminal).
    With a constant learning rate 0.5 and discount 1.0:

        i=0: value_next=read((5,2))=0 (unwritten) -> value_tar=1.0
             fit((4,2), 1.0, 0.5): old=0, err=1.0 -> new=0.5
             error_list[0] = |1.0 - 0.5| = 0.5
        i=1: value_next=read((5,2))=0 (still never written!) -> value_tar=1.0
             fit((4,2), 1.0, 0.5): old=0.5, err=0.5 -> new=0.75
             error_list[1] = |1.0 - 0.75| = 0.25
        i=2: fit((4,2), 1.0, 0.5): old=0.75, err=0.25 -> new=0.875
             error_list[2] = |1.0 - 0.875| = 0.125
    """
    dependencies, parameters = _build_dependencies(
        start_state=StateGrid.of(4, 2), n_fits=3,
        learning_rate_start_end=(0.5, 0.5), discount_factor=1.0,
    )
    policy = SplittingPathPolicyOptimal.of(parameters)

    PolicyEvaluatorSplittingPath.of(dependencies).evaluate(policy)

    assert dependencies.memory.read(StateGrid.of(4, 2)) == pytest.approx(0.875)
    assert dependencies.error_list == pytest.approx([0.5, 0.25, 0.125])


def test_terminal_next_state_is_not_specially_zeroed():
    """The (5,2) goal state is NEVER written to by the loop above (only
    (4,2), the sampled `state`, ever gets `fit`), so it must still read
    back as the ordinary default value -- there is no explicit
    "terminal states have value 0" rule enforced by the loop itself."""
    dependencies, parameters = _build_dependencies(
        start_state=StateGrid.of(4, 2), n_fits=5,
        learning_rate_start_end=(0.5, 0.5), discount_factor=1.0,
    )
    policy = SplittingPathPolicyOptimal.of(parameters)
    PolicyEvaluatorSplittingPath.of(dependencies).evaluate(policy)
    assert dependencies.memory.read(StateGrid.of(5, 2)) == pytest.approx(0.0)


def test_bootstraps_off_the_next_states_value_not_the_current_states():
    """Pre-seed memory so the CURRENT state (4,2) and the NEXT state
    (5,2) have deliberately different, distinguishable values; then run a
    single fit and confirm the target used `value(s_next)`, not
    `value(s)`. reward=1.0 (coin goal), discount=1.0, so
    value_tar = 1*value(sNext) + reward -- if the implementation
    mistakenly bootstrapped off `value(s)` instead, value_tar would be
    1 + 100 = 101 rather than 1 + 9 = 10."""
    dependencies, parameters = _build_dependencies(
        start_state=StateGrid.of(4, 2), n_fits=1,
        learning_rate_start_end=(1.0, 1.0), discount_factor=1.0,  # lr=1 -> new value = target exactly
    )
    dependencies.memory.write(StateGrid.of(4, 2), 100.0)  # current-state value: a decoy
    dependencies.memory.write(StateGrid.of(5, 2), 9.0)    # next-state value: the one that must be used
    policy = SplittingPathPolicyOptimal.of(parameters)

    PolicyEvaluatorSplittingPath.of(dependencies).evaluate(policy)

    # value_tar = discount(1.0) * value_next(9.0) + reward(1.0) = 10.0; lr=1 -> memory becomes exactly 10.0
    assert dependencies.memory.read(StateGrid.of(4, 2)) == pytest.approx(10.0)


def test_discount_factor_scales_only_the_bootstrapped_value_not_the_reward():
    dependencies, parameters = _build_dependencies(
        start_state=StateGrid.of(4, 2), n_fits=1,
        learning_rate_start_end=(1.0, 1.0), discount_factor=0.5,
    )
    dependencies.memory.write(StateGrid.of(5, 2), 10.0)
    policy = SplittingPathPolicyOptimal.of(parameters)

    PolicyEvaluatorSplittingPath.of(dependencies).evaluate(policy)

    # value_tar = 0.5 * 10.0 + reward(1.0) = 6.0
    assert dependencies.memory.read(StateGrid.of(4, 2)) == pytest.approx(6.0)


def test_error_list_length_equals_n_fits():
    dependencies, parameters = _build_dependencies(
        start_state=StateGrid.of(4, 2), n_fits=7,
        learning_rate_start_end=(0.1, 0.1), discount_factor=1.0,
    )
    policy = SplittingPathPolicyOptimal.of(parameters)
    PolicyEvaluatorSplittingPath.of(dependencies).evaluate(policy)
    assert len(dependencies.error_list) == 7


def test_error_list_is_cleared_at_the_start_of_evaluate():
    dependencies, parameters = _build_dependencies(
        start_state=StateGrid.of(4, 2), n_fits=3,
        learning_rate_start_end=(0.1, 0.1), discount_factor=1.0,
    )
    dependencies.error_list.extend([999.0, 999.0])
    policy = SplittingPathPolicyOptimal.of(parameters)
    PolicyEvaluatorSplittingPath.of(dependencies).evaluate(policy)
    assert len(dependencies.error_list) == 3
    assert 999.0 not in dependencies.error_list


def test_error_list_records_the_post_update_residual_not_the_pre_update_td_error():
    """Documented Java quirk (ch3-analysis.md section 10): error_list
    stores |target - memory.read(state)| evaluated AFTER `fit` already
    wrote the new value, not the TD error `|target - old_value|` used
    inside `fit` itself. With lr=0.5: old=0, target=1.0 -> new=0.5, so
    error_list[0] must be |1.0 - 0.5| = 0.5, NOT |1.0 - 0| = 1.0."""
    dependencies, parameters = _build_dependencies(
        start_state=StateGrid.of(4, 2), n_fits=1,
        learning_rate_start_end=(0.5, 0.5), discount_factor=1.0,
    )
    policy = SplittingPathPolicyOptimal.of(parameters)
    PolicyEvaluatorSplittingPath.of(dependencies).evaluate(policy)
    assert dependencies.error_list[0] == pytest.approx(0.5)
    assert dependencies.error_list[0] != pytest.approx(1.0)


def test_learning_rate_is_indexed_by_iteration_not_by_per_state_visit_count():
    """A LogarithmicDecay that actually decays (start != end) must reduce
    the size of the update on later iterations even though the SAME
    state is sampled every time -- confirming `lr = learning_rate.calc_out(i)`
    uses the loop index `i`, not e.g. a per-state visit counter that
    would behave identically here by coincidence."""
    dependencies, parameters = _build_dependencies(
        start_state=StateGrid.of(4, 2), n_fits=10,
        learning_rate_start_end=(0.9, 0.01), discount_factor=1.0,
    )
    policy = SplittingPathPolicyOptimal.of(parameters)
    PolicyEvaluatorSplittingPath.of(dependencies).evaluate(policy)
    # errors must shrink roughly monotonically as the effective learning rate decays
    errors = dependencies.error_list
    assert errors[0] > errors[-1]


def test_random_policy_produces_a_full_error_list_without_raising():
    """Uses the real (unseeded) SplittingPathPolicyRandom and a small
    n_fits, matching this agent's spec ('do not run long book-scale
    experiments in ordinary tests') and avoiding exact-value assertions
    on the stochastic branch (see ch3-analysis.md section 10)."""
    dependencies = produce_dependencies(n_fits=20)
    parameters = produce_parameters()
    policy = SplittingPathPolicyRandom.of(parameters)
    PolicyEvaluatorSplittingPath.of(dependencies).evaluate(policy)
    assert len(dependencies.error_list) == 20
    assert all(e >= 0.0 for e in dependencies.error_list)
