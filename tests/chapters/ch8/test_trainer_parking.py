"""Tests for the new ``chapters.ch8.domain.trainer.TrainerParking`` --
the chapter's central per-step loop.

Java reference: chapters.ch8.domain.trainer.core.TrainerParking
(C:\\JavaCode\\relexp-java\\src\\main\\java\\chapters\\ch8\\domain\\trainer\\core\\TrainerParking.java).

No dedicated Java test file exists for the trainer loop's step-by-step
mechanics in isolation (only end-to-end via ``TestCorrectPolicyWhenTrained``,
ported separately as a slow full-scale test in
test_correct_policy_when_trained.py). This file adds FOCUSED tests for
ch8-analysis.md section 6's five subtle sequencing rules -- each
independently easy to get backwards during translation and each
individually invisible in an end-to-end policy-table regression test
(which only checks the FINAL learned policy, not how it got there):

1. the next action a' is chosen with the SAME prob_random(t) computed
   for the CURRENT step t, not a freshly recomputed prob_random(t+1);
2. ExperienceParking.reward_average is the running average BEFORE this
   step's own update is applied;
3. the trainer uses the UNCLIPPED TD error (fit_memory's return value)
   to update the running average-reward estimate;
4. loop termination uses the PRE-transition state's step count, so a run
   performs max_steps + 1 total steps, not max_steps;
5. (covered separately in test_environment_parking.py at the
   EnvironmentParking level, since that's where the fee timing actually
   lives.)

The ordering tests (1-3) use fake Agent/Environment doubles wired
directly into ``TrainerDependenciesParking`` instead of the real
``AgentParking``/``EnvironmentParking``, so every value ``train()``
consumes is exactly known and nothing is left to chance -- this isolates
the trainer LOOP's own sequencing from the real components' arithmetic
(which is separately covered by test_agent_parking.py /
test_environment_parking.py / test_agent_memory.py). Point 4 is instead
verified against the REAL ``EnvironmentParking`` + ``ParkingParameters``,
since it is fundamentally about how ``is_max_steps_exceeded`` interacts
with the loop, not something a fake should paper over.
"""
import dataclasses

import pytest

from src.chapters.ch8.domain.environment import start_state_supplier
from src.chapters.ch8.domain.environment.action_parking import ActionParking
from src.chapters.ch8.domain.environment.fee_enum import FeeEnum
from src.chapters.ch8.domain.environment.state_parking import StateParking
from src.chapters.ch8.domain.environment.step_return_parking import StepReturnParking
from src.chapters.ch8.domain.trainer.trainer_dependencies_parking import TrainerDependenciesParking
from src.chapters.ch8.domain.trainer.trainer_parking import TrainerParking
from src.chapters.ch8.factory import agent_parking_parameters_factory, parking_parameters_factory, trainer_dep_factory
from src.chapters.ch8.factory import trainer_parameters_factory


class _OffsetDecay:
    """A fake LogarithmicDecay-alike whose output is a distinct,
    step-indexed value (`step + offset`), so a test can tell exactly
    which step's decay value a given call actually used."""

    def __init__(self, offset: float) -> None:
        self._offset = offset

    def calc_out(self, step: int) -> float:
        return step + self._offset


class _RecordingAgent:
    """Records every choose_action / fit_memory call it receives, and
    returns pre-scripted results in call order -- lets a test assert
    EXACTLY what arguments TrainerParking.train() passed in, and control
    exactly what it gets back."""

    def __init__(self, actions, td_errors) -> None:
        self._actions = iter(actions)
        self._td_errors = iter(td_errors)
        self.choose_action_calls = []  # list[(state, prob_random)]
        self.fit_memory_calls = []  # list[(experience, learning_rate)]

    def choose_action(self, state, prob_random):
        self.choose_action_calls.append((state, prob_random))
        return next(self._actions)

    def fit_memory(self, exp, learning_rate):
        self.fit_memory_calls.append((exp, learning_rate))
        return next(self._td_errors)


class _ScriptedEnvironment:
    """Returns pre-built StepReturnParking instances in order, one per
    step() call -- fully controls is_terminal/reward/state_new so the
    trainer loop's OWN bookkeeping (not the environment's) is what's
    under test."""

    def __init__(self, step_returns) -> None:
        self._step_returns = iter(step_returns)
        self.step_calls = []  # list[(state, action)]

    def step(self, state, action):
        self.step_calls.append((state, action))
        return next(self._step_returns)


@pytest.fixture
def scripted_run():
    """A deterministic two-step run: step 1 not terminal, step 2
    terminal (so the loop executes exactly twice)."""
    s0 = StateParking.of_start(0, FeeEnum.NotCharging)  # n_steps=0
    s1 = StateParking.of(1, FeeEnum.Charging, 1)
    s2 = StateParking.of(2, FeeEnum.NotCharging, 2)

    sr1 = StepReturnParking(state_new=s1, is_park=True, is_departing=False, is_terminal=False, reward=7.0)
    sr2 = StepReturnParking(state_new=s2, is_park=False, is_departing=True, is_terminal=True, reward=3.0)

    environment = _ScriptedEnvironment([sr1, sr2])
    # a0 chosen pre-loop; a1 chosen as the on-policy "next action" inside
    # iteration 1; a2 chosen inside iteration 2.
    agent = _RecordingAgent(
        actions=[ActionParking.ACCEPT, ActionParking.REJECT, ActionParking.ACCEPT],
        td_errors=[2.0, 5.0],
    )

    dependencies = TrainerDependenciesParking(
        agent=agent,
        environment=environment,
        trainer_parameters=None,
        start_state_supplier=lambda: s0,
        prob_random_decay=_OffsetDecay(0.1),
        learning_rate_decay=_OffsetDecay(0.2),
        learning_rate_reward_decay=_OffsetDecay(0.3),
    )
    trainer = TrainerParking.of(dependencies)
    trainer.train()
    return s0, s1, s2, agent, environment, trainer


def test_next_action_reuses_the_current_steps_prob_random_not_a_freshly_recomputed_one(scripted_run):
    """Point 1: the SECOND choose_action call (iteration 1's on-policy
    a') must use prob_random(t=0) == 0.1 -- the SAME value computed for
    the current step -- not prob_random(t=1) == 1.1, which a translator
    computing "the next state's prob_random" from scratch might use
    instead."""
    _s0, s1, _s2, agent, _environment, _trainer = scripted_run
    assert len(agent.choose_action_calls) == 3
    state_arg, prob_random_arg = agent.choose_action_calls[1]
    assert state_arg == s1
    assert prob_random_arg == pytest.approx(0.1)


def test_third_action_uses_the_second_steps_own_prob_random(scripted_run):
    _s0, _s1, s2, agent, _environment, _trainer = scripted_run
    state_arg, prob_random_arg = agent.choose_action_calls[2]
    assert state_arg == s2
    assert prob_random_arg == pytest.approx(1.1)


def test_experience_reward_average_is_read_before_this_steps_own_update(scripted_run):
    """Point 2: the FIRST fit_memory call's experience must carry
    reward_average == 0.0 (nothing accumulated yet); the SECOND call's
    experience must carry reward_average == the value AFTER iteration
    1's own dar update was applied (0.3 * 2.0 == 0.6), not 0.0 again and
    not already including iteration 2's own (not-yet-computed)
    contribution."""
    _s0, _s1, _s2, agent, _environment, _trainer = scripted_run
    assert len(agent.fit_memory_calls) == 2
    exp1, _lr1 = agent.fit_memory_calls[0]
    exp2, _lr2 = agent.fit_memory_calls[1]
    assert exp1.reward_average == pytest.approx(0.0)
    assert exp2.reward_average == pytest.approx(0.6)


def test_recorded_reward_average_is_read_after_this_steps_own_update(scripted_run):
    """Contrast with the previous test: the RECORDED
    MeasuresParkingTraining.reward_average (unlike the experience fed to
    fit_memory) IS read after this step's own dar update -- so the
    plotted/logged curve and the TD target intentionally see different
    "as-of" points in time for the same running estimate."""
    _s0, _s1, _s2, _agent, _environment, trainer = scripted_run
    measures = trainer.recorder.measures_list
    assert len(measures) == 2
    # iter 1: dar = learning_rate_reward_decay.calc_out(0) * td_error1 = 0.3 * 2.0 = 0.6
    assert measures[0].reward_average == pytest.approx(0.6)
    # iter 2: dar = learning_rate_reward_decay.calc_out(1) * td_error2 = 1.3 * 5.0 = 6.5
    # running total = 0.6 + 6.5 = 7.1
    assert measures[1].reward_average == pytest.approx(7.1)


def test_dar_uses_the_same_t_and_the_same_unclipped_td_error_just_computed(scripted_run):
    """Point 3: dar = learning_rate_avg_reward(t) * td_error, where
    td_error is EXACTLY fit_memory's (unclipped) return value for that
    same step -- verified transitively through the recorded
    reward_average trajectory above; this test additionally confirms the
    fit_memory call itself received the learning_rate (not the
    prob_random or avg-reward learning rate) for that step."""
    _s0, _s1, _s2, agent, _environment, _trainer = scripted_run
    _exp1, lr1 = agent.fit_memory_calls[0]
    _exp2, lr2 = agent.fit_memory_calls[1]
    assert lr1 == pytest.approx(0.2)  # learning_rate_decay.calc_out(0)
    assert lr2 == pytest.approx(1.2)  # learning_rate_decay.calc_out(1)


def test_reward_sum_accumulates_raw_step_rewards(scripted_run):
    _s0, _s1, _s2, _agent, _environment, trainer = scripted_run
    measures = trainer.recorder.measures_list
    assert measures[0].sum_rewards == pytest.approx(7.0)
    assert measures[1].sum_rewards == pytest.approx(10.0)


def test_n_occup_avg_is_the_cumulative_mean_of_the_new_states_occupancy(scripted_run):
    _s0, s1, s2, _agent, _environment, trainer = scripted_run
    measures = trainer.recorder.measures_list
    assert measures[0].n_occup_avg == pytest.approx(float(s1.n_occupied))
    assert measures[1].n_occup_avg == pytest.approx((s1.n_occupied + s2.n_occupied) / 2.0)


def test_loop_executes_exactly_once_per_scripted_step_including_the_terminal_one(scripted_run):
    _s0, _s1, _s2, _agent, environment, _trainer = scripted_run
    assert len(environment.step_calls) == 2


# ---------------------------------------------------------------------------
# Point 4 -- real-component off-by-one regression (loop termination uses the
# PRE-transition state, so the run performs max_steps + 1 total steps).
# ---------------------------------------------------------------------------


def test_train_performs_max_steps_plus_one_total_steps():
    """Uses the REAL EnvironmentParking/ParkingParameters with
    prob_arriving=prob_departing=0.0 so the run is fully deterministic
    (occupancy/fee never change, reward is always 0) -- isolating the
    loop-LENGTH question from any stochastic behavior."""
    max_steps = 5
    env_par = dataclasses.replace(
        parking_parameters_factory.for_test(), max_steps=max_steps, prob_arriving=0.0, prob_departing=0.0)
    agent_par = agent_parking_parameters_factory.for_test()
    tp = trainer_parameters_factory.for_running()
    start_sup = start_state_supplier.of_defined(0, FeeEnum.NotCharging)
    dependencies = trainer_dep_factory.get_trainer_dependencies_parking(agent_par, env_par, tp, start_sup)

    trainer = TrainerParking.of(dependencies)
    trainer.train()

    assert len(trainer.recorder.measures_list) == max_steps + 1


def test_train_with_no_arrivals_or_departures_produces_zero_reward_throughout():
    max_steps = 5
    env_par = dataclasses.replace(
        parking_parameters_factory.for_test(), max_steps=max_steps, prob_arriving=0.0, prob_departing=0.0)
    agent_par = agent_parking_parameters_factory.for_test()
    tp = trainer_parameters_factory.for_running()
    start_sup = start_state_supplier.of_defined(0, FeeEnum.NotCharging)
    dependencies = trainer_dep_factory.get_trainer_dependencies_parking(agent_par, env_par, tp, start_sup)

    trainer = TrainerParking.of(dependencies)
    trainer.train()

    assert trainer.recorder.measures_list[-1].sum_rewards == pytest.approx(0.0)
    assert all(m.n_occup_avg == pytest.approx(0.0) for m in trainer.recorder.measures_list)
