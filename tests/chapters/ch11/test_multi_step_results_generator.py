"""Tests for chapters.ch11's ``MultiStepResultsGenerator`` -- the
algorithmic core of the chapter: turns one episode's experiences into
per-step n-step value targets, advantages, and TD errors.

Java reference: chapters.ch11.domain.trainer.multisteps.MultiStepResultsGenerator
(C:\\JavaCode\\relexp-java\\src\\main\\java\\chapters\\ch11\\domain\\trainer\\multisteps\\MultiStepResultsGenerator.java),
translated from
C:\\JavaCode\\relexp-java\\src\\test\\java\\chapters\\ch11\\TestMultiStepResultsGenerator.java.

Per ch11-analysis.md sections 6/7/10, THIS IS THE HIGHEST-PRIORITY TEST
FILE for the chapter: it pins the exact numeric ``value_target``/
``advantage``/``is_future_outside_or_terminal`` outputs (not just
structural shape) for step horizons 1, 3, 5 at gamma 1.0 and 0.5, ported
literally from the Java ``@CsvSource`` tables including their inline
comments explaining each expected number's derivation.

n-step return formula (ch11-analysis.md section 6):
``G(k:k+n) = sum_{i=0}^{n-1} gamma^i * R(k+i) + gamma^n * V(S(k+n))``
when ``k+n`` is still inside the episode; otherwise (window runs past the
episode end) it is just the discounted reward sum with NO bootstrap term.
The "future" state used for bootstrapping is ``state_new_at_time(idx_end
- 1)`` -- the state AFTER the last reward-contributing step, not
``state_at_time(idx_end)`` -- an intentional off-by-one that must be
preserved exactly. Advantage = ``value_target - read_critic(state_at_step)``,
using the state the step STARTED from (fresh critic read at
data-generation time, not the future/bootstrap state).

CRITIC ERROR SEMANTICS (ch11-analysis.md sections 6/10 -- the second
piece this agent was explicitly told to encode as INTENTIONAL, not a bug
to "fix"): elsewhere in the chapter (``TrainingDataCreator``), the critic
is fit using the clipped ADVANTAGE itself as its error signal, not a
freshly computed ``value_target - V(s)``. That is not exercised directly
in this file (which tests ``MultiStepResultsGenerator`` in isolation, not
the fit loop), but the ``advantage`` values pinned here are exactly the
quantity that downstream fitting reuses verbatim -- this file is the
ground truth those numbers must match. See ``test_training_data_creator.py``
for the direct assertion that critic fitting reuses the clipped advantage
rather than a separately computed error.

Assumed module paths: ``src/chapters/ch11/domain/trainer/multi_step_results_generator.py``
(``MultiStepResultsGenerator.of(dependencies).generate(experiences) ->
list[MultiStepResult]`` -- a plain list, no Java-style wrapper class per
ch11-analysis.md section 9), ``src/chapters/ch11/domain/trainer/multi_step_result.py``
(``MultiStepResult`` dataclass with ``value_target``, ``advantage``,
``td_error``, and ``is_state_future_terminal_or_not_present() -> bool``),
``src/chapters/ch11/domain/trainer/experience_lunar.py`` (``ExperienceLunar``),
``src/chapters/ch11/domain/trainer/trainer_dependencies_lunar.py``.
"""
import dataclasses

import pytest

from src.chapters.ch11.domain.agent.agent_lunar import AgentLunar
from src.chapters.ch11.domain.environment.environment_lunar import EnvironmentLunar
from src.chapters.ch11.domain.environment.start_state_suppliers import (
    StartStateSupplierRandomHeightZeroSpeed,
)
from src.chapters.ch11.domain.environment.state_lunar import StateLunar
from src.chapters.ch11.domain.environment.step_return_lunar import StepReturnLunar
from src.chapters.ch11.domain.environment.radial_basis_adapter import as_input
from src.chapters.ch11.domain.trainer.experience_lunar import ExperienceLunar
from src.chapters.ch11.domain.trainer.multi_step_results_generator import MultiStepResultsGenerator
from src.chapters.ch11.domain.trainer.trainer_dependencies_lunar import TrainerDependencies
from src.chapters.ch11.factory.lunar_agent_params_factory import new_default as new_default_agent_params
from src.chapters.ch11.factory.lunar_env_params_factory import produce_default as produce_default_env
from src.chapters.ch11.factory.trainer_params_factory import new_default as new_default_trainer_params
from src.chapters.ch11.factory.trainer_params_factory import of as trainer_params_of
from src.core.gadget.training.train_data_err import TrainDataErr

N_EPOCHS = 20
N_EPISODES = 100
TOL_CRITIC = 0.01
TOL = 1e-4
LEARNING_RATE_CRITIC = 0.1


def _exp_not_fail(reward: float, is_terminal: bool) -> ExperienceLunar:
    state = StateLunar.zero_pos_and_speed()
    state_new = StateLunar.zero_pos_and_speed()
    return ExperienceLunar.of(state, 0.0, StepReturnLunar.of_not_fail(state_new, is_terminal, reward))


# rewards of experiences: 1, 0, 1, 1, 1  (exp index 4 is terminal)
EXPERIENCES_SPREAD_ONES = [
    _exp_not_fail(1, False),
    _exp_not_fail(0, False),
    _exp_not_fail(1, False),
    _exp_not_fail(1, False),
    _exp_not_fail(1, True),
]

# rewards: 0,0,0,0,0,-100 (last experience terminal)
EXPERIENCES_ONE_BIG_MINUS_IN_END = [_exp_not_fail(0, False)] * 5 + [_exp_not_fail(-100, True)]


def _create_generator(step_horizon: int, gamma: float):
    """Mirrors the Java test's ``createGenerator`` EXACTLY, including its
    subtle split between two different ``TrainerParameters`` instances:
    the AGENT's critic-memory RBF network is built with a separate
    ``TrainerParameters`` (learning_rate_critic=0.1, n_fits=20) used only
    for ``fit_critic`` convergence speed in ``_fit_memory`` below, while
    ``dependencies.trainer_parameters`` (used by the generator itself for
    ``gamma``/``n_steps_horizon``/``gamma_pow_n``) keeps the DEFAULT
    learning_rate_critic/n_fits and only overrides step_horizon/gamma/
    n_episodes. This is a real Java quirk, not a translation error --
    preserved deliberately so the fitted-critic test cases converge with
    the same precision as the Java test."""
    ep = produce_default_env()
    ap = new_default_agent_params(ep)
    tp_for_agent = dataclasses.replace(
        new_default_trainer_params(), learning_rate_critic=LEARNING_RATE_CRITIC, n_fits=N_EPOCHS)
    trainer_parameters = dataclasses.replace(trainer_params_of(step_horizon, N_EPISODES), gamma=gamma)
    dependencies = TrainerDependencies(
        agent=AgentLunar.zero_weights(ap, tp_for_agent, ep),
        environment=EnvironmentLunar.create_default(),
        trainer_parameters=trainer_parameters,
        start_state_supplier=StartStateSupplierRandomHeightZeroSpeed.create(ep),
    )
    return MultiStepResultsGenerator.of(dependencies), dependencies


def _fit_memory(agent, v_target: float) -> None:
    _fit_memory_at(agent, StateLunar.zero_pos_and_speed(), v_target)


def _fit_memory_at(agent, state, v_target: float) -> None:
    in_ = as_input(state)
    for _ in range(N_EPOCHS):
        err = v_target - agent.read_critic(state)
        data = TrainDataErr.empty()
        data.add_list_in(in_, err)
        agent.fit_critic(data)


def _assert_result(result, value, advantage, is_fut_outside):
    assert result.value_target == pytest.approx(value, abs=TOL)
    assert result.advantage == pytest.approx(advantage, abs=TOL)
    assert result.is_state_future_terminal_or_not_present() == is_fut_outside


# ---------------------------------------------------------------------------
# Basic sanity: zero-weight critic, correct number of results
# ---------------------------------------------------------------------------


def test_zero_weight_critic_reads_zero():
    _generator, dependencies = _create_generator(4, 1.0)
    assert dependencies.agent.read_critic(StateLunar.zero_pos_and_speed()) == pytest.approx(0.0, abs=0.0)


def test_generate_returns_one_result_per_experience():
    generator, _dependencies = _create_generator(4, 1.0)
    results = generator.generate(EXPERIENCES_SPREAD_ONES)
    assert len(results) == 5


def test_fitted_critic_reads_the_fitted_value():
    _generator, dependencies = _create_generator(4, 1.0)
    _fit_memory(dependencies.agent, 1.0)
    assert dependencies.agent.read_critic(StateLunar.zero_pos_and_speed()) == pytest.approx(1.0, abs=TOL_CRITIC)


# ---------------------------------------------------------------------------
# Step horizon 1, gamma 1.0, zero-weight critic -- ground-truth n-step
# value/advantage numbers, ported literally from the Java @CsvSource.
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("step, value, advantage, is_fut_outside", [
    (0, 1, 1, False),
    (1, 0, 0, False),
    (2, 1, 1, False),
])
def test_step_horizon_1_gamma_1(step, value, advantage, is_fut_outside):
    generator, _dependencies = _create_generator(1, 1.0)
    results = generator.generate(EXPERIENCES_SPREAD_ONES)
    _assert_result(results[step], value, advantage, is_fut_outside)


# ---------------------------------------------------------------------------
# Step horizon 3, gamma 1.0, zero-weight critic
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("step, value, advantage, is_fut_outside", [
    (0, 2, 2, False),
    (1, 2, 2, False),  # exp 1+3=4 is not terminalOrOutside
    (2, 3, 3, True),   # exp 2+3=5 is terminalOrOutside
])
def test_step_horizon_3_gamma_1(step, value, advantage, is_fut_outside):
    generator, _dependencies = _create_generator(3, 1.0)
    results = generator.generate(EXPERIENCES_SPREAD_ONES)
    _assert_result(results[step], value, advantage, is_fut_outside)


# ---------------------------------------------------------------------------
# Step horizon 5, gamma 1.0, zero-weight critic
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("step, value, advantage, is_fut_outside", [
    (0, 4, 4, True),  # exp 0+5=5 is terminalOrOutside
    (1, 3, 3, True),  # exp 1+5=6 is terminalOrOutside
    (2, 3, 3, True),  # exp 2+5=7 is terminalOrOutside
])
def test_step_horizon_5_gamma_1(step, value, advantage, is_fut_outside):
    generator, _dependencies = _create_generator(5, 1.0)
    results = generator.generate(EXPERIENCES_SPREAD_ONES)
    _assert_result(results[step], value, advantage, is_fut_outside)


# ---------------------------------------------------------------------------
# Step horizon 3, gamma 1.0, critic FITTED to read exactly 1.0 everywhere
# (all experiences share the same zero_pos_and_speed state, per _exp_not_fail).
# advantage = returnMinusBase + value(sFut) - value(s) = value - value(s)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("step, value, advantage, is_fut_outside", [
    (0, 3, 2, False),  # returnMinusBase=2, value(sFut)=1 => value=3, adv=3-1=2
    (1, 3, 2, False),  # returnMinusBase=2, value(sFut)=1 => value=3, adv=3-1=2
    (2, 3, 2, True),   # returnMinusBase=3, value(sFut)=0 => value=3, adv=3-1=2
    (4, 1, 0, True),   # returnMinusBase=1, value(sFut)=0 => value=1, adv=1-1=0
])
def test_step_horizon_3_gamma_1_critic_fitted_to_one(step, value, advantage, is_fut_outside):
    generator, dependencies = _create_generator(3, 1.0)
    _fit_memory(dependencies.agent, 1.0)
    results = generator.generate(EXPERIENCES_SPREAD_ONES)
    _assert_result(results[step], value, advantage, is_fut_outside)


# ---------------------------------------------------------------------------
# Step horizon 3, gamma 0.5, zero-weight critic
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("step, value, advantage, is_fut_outside", [
    (0, 1.25, 1.25, False),  # returnMinusBase=1+0+.25, value(sFut)=0 => value=1.25, adv=1.25-0
    (1, 0.75, 0.75, False),  # returnMinusBase=0+0.5+0.25, value(sFut)=0 => value=0.75, adv=0.75-0
])
def test_step_horizon_3_gamma_0dot5(step, value, advantage, is_fut_outside):
    generator, _dependencies = _create_generator(3, 0.5)
    results = generator.generate(EXPERIENCES_SPREAD_ONES)
    _assert_result(results[step], value, advantage, is_fut_outside)


# ---------------------------------------------------------------------------
# Step horizon 3, gamma 0.5, critic fitted to 1.0, rewards 0,0,0,0,0,-100
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("step, value, advantage, is_fut_outside", [
    (0, 0.125, -0.875, False),   # returnMinusBase=0, value(sFut)=0.5^3*1=1/8 => value=0.125, adv=0.125-1=-0.875
    (2, 0.125, -0.875, False),   # returnMinusBase=0+0.5^3*0=0, value(sFut)=1/8 => value=0.125, adv=-0.875
    (3, -25, -26, True),         # returnMinusBase=0+0.5^2*-100=-25, value(sFut)=0 => value=-25, adv=-26
])
def test_one_big_minus_in_end_experience(step, value, advantage, is_fut_outside):
    generator, dependencies = _create_generator(3, 0.5)
    _fit_memory(dependencies.agent, 1.0)
    results = generator.generate(EXPERIENCES_ONE_BIG_MINUS_IN_END)
    _assert_result(results[step], value, advantage, is_fut_outside)


# ---------------------------------------------------------------------------
# Additional RL-correctness test: the "future" state used for bootstrapping
# must be the state stepped INTO (stepReturn.state_new), never the
# CURRENT (pre-action) state -- a classic "used current instead of next
# state" bug. Two widely-separated states (RBF locality keeps their
# critic reads distinguishable) are fitted to very different targets so
# the two candidate bootstrap values are unambiguous.
# ---------------------------------------------------------------------------


def test_value_target_bootstraps_from_the_next_state_not_the_current_state():
    generator, dependencies = _create_generator(1, 1.0)
    agent = dependencies.agent

    s_current = StateLunar.of(0.0, 0.0)
    s_next = StateLunar.of(4.0, 0.0)
    s_after_next = StateLunar.of(2.0, 0.0)

    _fit_memory_at(agent, s_current, 10.0)
    _fit_memory_at(agent, s_next, 1.0)

    experiences = [
        ExperienceLunar.of(s_current, 0.0, StepReturnLunar.of_not_fail(s_next, False, 5.0)),
        ExperienceLunar.of(s_next, 0.0, StepReturnLunar.of_not_fail(s_after_next, True, 0.0)),
    ]
    results = generator.generate(experiences)

    # n=1, gamma=1: value_target(step 0) = reward + V(s_next) ~= 5 + 1 = 6,
    # NOT reward + V(s_current) ~= 5 + 10 = 15 (would be the bug).
    correct_using_next_state = 5.0 + 1.0
    wrong_using_current_state = 5.0 + 10.0
    value_target = results[0].value_target
    assert abs(value_target - correct_using_next_state) < abs(value_target - wrong_using_current_state)
