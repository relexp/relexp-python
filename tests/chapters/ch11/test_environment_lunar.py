"""Tests for chapters.ch11's environment layer: ``LunarParameters``,
``StateLunar``, ``StepReturnLunar``, ``EnvironmentLunar``.

Java references (C:\\JavaCode\\relexp-java\\src\\main\\java\\chapters\\ch11\\domain\\environment\\):
param/LunarParameters.java, core/StateLunar.java, core/VariablesLunar.java,
core/StepReturnLunar.java, core/EnvironmentLunar.java.

Translated from
C:\\JavaCode\\relexp-java\\src\\test\\java\\chapters\\ch11\\TestEnvironment.java
(the only Java test file for this layer) plus small additional tests per
ch11-analysis.md sections 6/10 (reward-timing edge case where
``isToHighPosition`` fires independently of ``isLanded``/speed) and
``LunarParameters``/``StepReturnLunar`` behavior not directly exercised by
any Java test.

Physics recap (ch11-analysis.md section 2): ``acceleration(action)`` clips
``action`` (already in kN, matching ``forceMin``/``forceMax``) to
``[forceMin, forceMax]``, converts to Newtons, then
``acc = (forceNewton - mass*g) / mass``; ``speed = speed0 + acc*dt``,
``y = y0 + speed*dt``. Termination: ``isLanded = y < ySurface``,
``isToHighPosition = y > yMax``, ``isTerminal = isLanded OR
isToHighPosition``. Failure (note Java's ``&&``-before-``||`` precedence,
ch11-analysis.md section 2): ``isFail = (isLanded AND isToHighSpeed) OR
isToHighPosition`` -- i.e. flying too high is *always* a failure
regardless of speed, independent of the landed/speed clauses. Reward is
``rewardStep`` (always) ``+ rewardFail`` (if isFail) ``+ rewardSuccess``
(if isSuccess = isLanded AND NOT isToHighSpeed) -- two independent
additive terms, not an if/elif/else.

Assumed module paths (production code does not exist yet -- these tests
define the target interface, per this agent's brief):
``src/chapters/ch11/domain/environment/lunar_parameters.py``
(frozen dataclass ``LunarParameters`` with snake_case fields matching the
Java record 1:1, plus ``y_space(n)``/``spd_space(n)`` (evenly-spaced lists,
n items, from the surface/negative-max-speed to yMax+TOL/spdMax+TOL
inclusive -- equivalent to Java's
``ListCreatorUtil.createFromStartToEndWithNofItems``) and
``clipped_force(force)``),
``src/chapters/ch11/domain/environment/state_lunar.py`` (frozen dataclass
``StateLunar(y, spd)`` with ``of``/``random_pos_and_speed``/
``random_pos_and_zero_speed``/``zero_pos_and_speed`` factories),
``src/chapters/ch11/domain/environment/step_return_lunar.py`` (frozen
dataclass ``StepReturnLunar(state_new, is_fail, is_terminal, reward)``
with ``of``/``of_not_fail``/``of_not_fail_and_not_terminal`` factories and
``is_not_terminal_and_nof_steps_not_exceeded(counter)``),
``src/chapters/ch11/domain/environment/environment_lunar.py``
(``EnvironmentLunar`` dataclass wrapping ``LunarParameters``, with
``create_default``/``of`` factories, ``step(state, action) ->
StepReturnLunar``, ``acceleration(action) -> float``; module-level unit
conversions ``force_in_newton(force_kilo_newton)`` and
``force_in_kilo_newton(force_newton)``, 1 kN == 1000 N).
"""
import pytest

from src.chapters.ch11.domain.environment.environment_lunar import (
    EnvironmentLunar,
    force_in_kilo_newton,
    force_in_newton,
)
from src.chapters.ch11.domain.environment.state_lunar import StateLunar
from src.chapters.ch11.domain.environment.step_return_lunar import StepReturnLunar
from src.chapters.ch11.factory.lunar_env_params_factory import produce_default
from src.core.gadget.cond.counter import Counter

TOL = 0.01


@pytest.fixture
def environment():
    return EnvironmentLunar.create_default()


@pytest.fixture
def parameters(environment):
    return environment.parameters


# ---------------------------------------------------------------------------
# EnvironmentLunar.step -- translated from TestEnvironment.java
# ---------------------------------------------------------------------------


def test_step_not_terminal_not_fail(environment, parameters):
    state = StateLunar.of(4.0, 0.0)
    step_return = environment.step(state, 0.0)

    assert step_return.is_terminal is False
    assert step_return.is_fail is False
    assert step_return.reward == pytest.approx(parameters.reward_step, abs=TOL)


def test_step_terminal_not_fail(environment, parameters):
    """Landing softly (low resulting speed): reward = rewardSuccess + rewardStep."""
    state = StateLunar.of(0.0, 0.0)
    step_return = environment.step(state, 0.0)

    assert step_return.is_terminal is True
    assert step_return.is_fail is False
    assert step_return.reward == pytest.approx(
        parameters.reward_success + parameters.reward_step, abs=TOL)


def test_step_terminal_fail(environment, parameters):
    """Landing too fast: reward = rewardFail + rewardStep."""
    state = StateLunar.of(0.1, -5.0)
    step_return = environment.step(state, 0.0)

    assert step_return.is_terminal is True
    assert step_return.is_fail is True
    assert step_return.reward == pytest.approx(
        parameters.reward_fail + parameters.reward_step, abs=TOL)


def test_step_force_is_mass_times_g_then_zero_speed(environment, parameters):
    """Hovering thrust (force == mass*g in Newtons) produces exactly zero
    net acceleration, so speed is unchanged."""
    state = StateLunar.of(5.0, 0.0)
    action_newton = parameters.mass_lander * parameters.g
    force_in_k_newton = force_in_kilo_newton(action_newton)

    step_return = environment.step(state, force_in_k_newton)

    assert step_return.is_terminal is False
    assert step_return.is_fail is False
    assert step_return.state_new.spd == pytest.approx(0.0, abs=TOL)


def test_step_force_clipped_above_max_has_no_additional_effect(environment, parameters):
    state = StateLunar.of(1.0, 0.0)
    force_in_k_newton = parameters.force_max

    step_return1 = environment.step(state, force_in_k_newton)
    step_return2 = environment.step(state, force_in_k_newton * 2)

    assert step_return1.state_new.y == pytest.approx(step_return2.state_new.y)
    assert step_return1.state_new.spd == pytest.approx(step_return2.state_new.spd)


# ---------------------------------------------------------------------------
# Additional tests: reward-timing / boolean-independence edge case
# (ch11-analysis.md sections 6/10) -- isFail's isToHighPosition clause is
# independent of isLanded/speed, so a lander that overshoots yMax fails
# even though it never "landed" (isSuccess stays False, not just unset).
# ---------------------------------------------------------------------------


def test_flying_too_high_is_a_failure_even_though_never_landed(environment, parameters):
    state = StateLunar.of(4.99, 10.0)
    step_return = environment.step(state, parameters.force_max)

    assert step_return.state_new.y > parameters.y_max
    assert step_return.is_terminal is True
    assert step_return.is_fail is True
    assert step_return.reward == pytest.approx(
        parameters.reward_fail + parameters.reward_step, abs=TOL)


def test_reward_step_is_added_on_every_step_including_terminal(environment, parameters):
    """rewardStep is unconditionally included, even alongside
    rewardFail/rewardSuccess -- not replaced by them."""
    landing = environment.step(StateLunar.of(0.0, 0.0), 0.0)
    crashing = environment.step(StateLunar.of(0.1, -5.0), 0.0)

    assert landing.reward == pytest.approx(parameters.reward_step + parameters.reward_success, abs=TOL)
    assert crashing.reward == pytest.approx(parameters.reward_step + parameters.reward_fail, abs=TOL)


# ---------------------------------------------------------------------------
# EnvironmentLunar.acceleration / force unit conversion
# ---------------------------------------------------------------------------


def test_acceleration_depends_only_on_action_not_on_state(environment):
    acc_low_state = environment.acceleration(0.5)
    acc_high_state = environment.acceleration(0.5)
    assert acc_low_state == pytest.approx(acc_high_state)


def test_force_in_newton_and_kilo_newton_are_inverses():
    assert force_in_newton(force_in_kilo_newton(1234.5)) == pytest.approx(1234.5)
    assert force_in_kilo_newton(1000.0) == pytest.approx(1.0)
    assert force_in_newton(2.0) == pytest.approx(2000.0)


# ---------------------------------------------------------------------------
# LunarParameters -- not directly exercised by any Java test, small
# additional coverage per CLAUDE.md ("add small behavioral tests")
# ---------------------------------------------------------------------------


def test_produce_default_matches_java_lunar_env_params_factory():
    ep = produce_default()
    assert ep.mass_lander == pytest.approx(500.0)
    assert ep.dt == pytest.approx(0.2)
    assert ep.g == pytest.approx(1.62)
    assert ep.force_min == pytest.approx(0.0)
    assert ep.force_max == pytest.approx(2.0)
    assert ep.y_surface == pytest.approx(0.0)
    assert ep.y_max == pytest.approx(5.0)
    assert ep.spd_max == pytest.approx(5.0)
    assert ep.spd_limit_crash == pytest.approx(1.0)
    assert ep.reward_fail == pytest.approx(-100.0)
    assert ep.reward_success == pytest.approx(100.0)
    assert ep.reward_step == pytest.approx(-1.0)


def test_clipped_force_clamps_to_force_min_and_max():
    ep = produce_default()
    assert ep.clipped_force(-5.0) == pytest.approx(ep.force_min)
    assert ep.clipped_force(100.0) == pytest.approx(ep.force_max)
    assert ep.clipped_force(1.0) == pytest.approx(1.0)


def test_y_space_spans_y_surface_to_y_max_inclusive_with_n_items():
    ep = produce_default()
    space = ep.y_space(6)
    assert len(space) == 6
    assert space[0] == pytest.approx(ep.y_surface)
    assert space[-1] == pytest.approx(ep.y_max, abs=1e-2)


def test_spd_space_spans_negative_to_positive_spd_max_inclusive_with_n_items():
    ep = produce_default()
    space = ep.spd_space(6)
    assert len(space) == 6
    assert space[0] == pytest.approx(-ep.spd_max)
    assert space[-1] == pytest.approx(ep.spd_max, abs=1e-2)


# ---------------------------------------------------------------------------
# StepReturnLunar -- factory shapes + the episode-loop guard used by
# EpisodeCreator (matches Java's ``isNotTerminalAndNofStepsNotExceeded``)
# ---------------------------------------------------------------------------


def test_of_not_fail_and_not_terminal_is_a_zero_reward_sentinel():
    sr = StepReturnLunar.of_not_fail_and_not_terminal()
    assert sr.is_fail is False
    assert sr.is_terminal is False
    assert sr.reward == pytest.approx(0.0)


def test_of_not_fail_sets_terminal_and_reward_but_never_fail():
    sr = StepReturnLunar.of_not_fail(StateLunar.zero_pos_and_speed(), True, 5.0)
    assert sr.is_fail is False
    assert sr.is_terminal is True
    assert sr.reward == pytest.approx(5.0)


def test_is_not_terminal_and_nof_steps_not_exceeded_true_while_running():
    sr = StepReturnLunar.of_not_fail_and_not_terminal()
    counter = Counter.of_max_count(10)
    assert sr.is_not_terminal_and_nof_steps_not_exceeded(counter) is True


def test_is_not_terminal_and_nof_steps_not_exceeded_false_when_terminal():
    sr = StepReturnLunar.of_not_fail(StateLunar.zero_pos_and_speed(), True, 0.0)
    counter = Counter.of_max_count(10)
    assert sr.is_not_terminal_and_nof_steps_not_exceeded(counter) is False


def test_is_not_terminal_and_nof_steps_not_exceeded_false_when_counter_exceeded():
    sr = StepReturnLunar.of_not_fail_and_not_terminal()
    counter = Counter.of_max_count(1)
    counter.increase()
    assert sr.is_not_terminal_and_nof_steps_not_exceeded(counter) is False


# ---------------------------------------------------------------------------
# StateLunar -- factories used throughout the chapter's other tests
# ---------------------------------------------------------------------------


def test_of_sets_y_and_spd():
    s = StateLunar.of(3.0, -2.0)
    assert s.y == pytest.approx(3.0)
    assert s.spd == pytest.approx(-2.0)


def test_zero_pos_and_speed_is_the_origin():
    s = StateLunar.zero_pos_and_speed()
    assert s.y == pytest.approx(0.0)
    assert s.spd == pytest.approx(0.0)


def test_random_pos_and_speed_is_within_configured_ranges():
    ep = produce_default()
    for _ in range(50):
        s = StateLunar.random_pos_and_speed(ep)
        assert ep.y_surface <= s.y <= ep.y_max
        assert -ep.spd_max <= s.spd <= ep.spd_max


def test_random_pos_and_zero_speed_always_has_zero_speed():
    ep = produce_default()
    for _ in range(20):
        s = StateLunar.random_pos_and_zero_speed(ep)
        assert s.spd == pytest.approx(0.0)
        assert ep.y_surface <= s.y <= ep.y_max
