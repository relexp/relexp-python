"""Tests for chapters.ch11's factories and small parameter-object
behaviors not covered by a dedicated Java test file.

Java references (C:\\JavaCode\\relexp-java\\src\\main\\java\\chapters\\ch11\\factory\\):
LunarAgentParamsFactory.java, TrainerParamsFactory.java,
RbfMemoryFactory.java, DependencyFactory.java (``LunarEnvParamsFactory``'s
defaults are exercised in ``test_environment_lunar.py``). None of these
factories has a Java test file (ch11-analysis.md section 7); added per
CLAUDE.md/this agent's spec. Also covers ``AgentParameters.clip_advantage``/
``clip_td_error`` and ``TrainerParameters.gamma_pow_n`` -- both used
throughout the chapter's core algorithm but never directly asserted by
any single Java test in isolation.

Assumed module paths: ``src/chapters/ch11/factory/lunar_agent_params_factory.py``
(``new_default(env_parameters) -> AgentParameters``, module-level
function per this codebase's ``@UtilityClass``-to-module convention, see
``tests/chapters/ch10/test_factory_cannon.py``),
``src/chapters/ch11/factory/trainer_params_factory.py``
(``new_default() -> TrainerParameters``, ``of(step_horizon, n_episodes)
-> TrainerParameters``), ``src/chapters/ch11/factory/rbf_memory_factory.py``
(``create_memory_many_centers(agent_parameters, env_parameters,
learning_rate) -> RbfNetwork``), ``src/chapters/ch11/factory/dependency_factory.py``
(``produce(env_parameters, step_horizon, n_episodes) -> TrainerDependencies``,
module constant ``MAX_START_SPD = -2.0``).
"""
import dataclasses

import pytest

from src.chapters.ch11.factory.dependency_factory import MAX_START_SPD, produce
from src.chapters.ch11.factory.lunar_agent_params_factory import new_default as new_default_agent_params
from src.chapters.ch11.factory.lunar_env_params_factory import produce_default as produce_default_env
from src.chapters.ch11.factory.rbf_memory_factory import create_memory_many_centers
from src.chapters.ch11.factory.trainer_params_factory import new_default as new_default_trainer_params
from src.chapters.ch11.factory.trainer_params_factory import of as trainer_params_of


@pytest.fixture
def env_parameters():
    return produce_default_env()


# ---------------------------------------------------------------------------
# LunarAgentParamsFactory
# ---------------------------------------------------------------------------


def test_new_default_agent_parameters_kernel_counts_and_bounds(env_parameters):
    p = new_default_agent_params(env_parameters)
    assert p.n_kernels_y == 6
    assert p.n_kernels_speed == 6
    assert p.init_weight_log_std == pytest.approx(0.25)
    assert p.grad_mean_max == pytest.approx(0.1)
    assert p.grad_std_max == pytest.approx(0.01)
    assert p.td_max == pytest.approx(10.0)
    assert p.adv_max == pytest.approx(10.0)


def test_new_default_agent_parameters_gammas_derived_from_sigmas(env_parameters):
    """sigma_y = REL_SIGMA*(yMax-ySurface)/(nKernelsY-1) = 0.75*5/5 = 0.75
    sigma_spd = REL_SIGMA*(spdMax*2)/(nKernelsSpd-1) = 0.75*10/5 = 1.5
    gamma(sigma) = 1/(2*sigma^2)."""
    p = new_default_agent_params(env_parameters)
    expected_gamma_y = 1.0 / (2.0 * 0.75 ** 2)
    expected_gamma_spd = 1.0 / (2.0 * 1.5 ** 2)
    assert p.gammas[0] == pytest.approx(expected_gamma_y)
    assert p.gammas[1] == pytest.approx(expected_gamma_spd)


def test_clip_advantage_clamps_symmetrically(env_parameters):
    p = new_default_agent_params(env_parameters)
    assert p.clip_advantage(p.adv_max * 100) == pytest.approx(p.adv_max)
    assert p.clip_advantage(-p.adv_max * 100) == pytest.approx(-p.adv_max)
    assert p.clip_advantage(p.adv_max / 2) == pytest.approx(p.adv_max / 2)


def test_clip_td_error_clamps_symmetrically(env_parameters):
    p = new_default_agent_params(env_parameters)
    assert p.clip_td_error(p.td_max * 100) == pytest.approx(p.td_max)
    assert p.clip_td_error(-p.td_max * 100) == pytest.approx(-p.td_max)
    assert p.clip_td_error(p.td_max / 2) == pytest.approx(p.td_max / 2)


# ---------------------------------------------------------------------------
# TrainerParamsFactory
# ---------------------------------------------------------------------------


def test_new_default_trainer_parameters():
    tp = new_default_trainer_params()
    assert tp.n_steps_max == 100
    assert tp.n_episodes == 5000
    assert tp.gamma == pytest.approx(0.99)
    assert tp.n_steps_horizon == 5
    assert tp.learning_rate_critic == pytest.approx(1e-2)
    assert tp.learning_rate_actor == pytest.approx(1e-2)
    assert tp.n_fits == 1


def test_of_overrides_step_horizon_and_episodes_only():
    tp = trainer_params_of(step_horizon=7, n_episodes=42)
    assert tp.n_steps_horizon == 7
    assert tp.n_episodes == 42
    # everything else keeps the default
    assert tp.gamma == pytest.approx(0.99)
    assert tp.learning_rate_critic == pytest.approx(1e-2)
    assert tp.n_fits == 1


def test_gamma_pow_n_is_gamma_to_the_step_horizon():
    tp = trainer_params_of(step_horizon=4, n_episodes=10)
    assert tp.gamma_pow_n() == pytest.approx(0.99 ** 4)


def test_gamma_pow_n_with_gamma_one_is_always_one():
    tp = dataclasses.replace(trainer_params_of(step_horizon=20, n_episodes=10), gamma=1.0)
    assert tp.gamma_pow_n() == pytest.approx(1.0)


# ---------------------------------------------------------------------------
# RbfMemoryFactory -- regular grid, position-then-speed kernel order
# ---------------------------------------------------------------------------


def test_create_memory_many_centers_has_full_grid_of_kernels(env_parameters):
    p = new_default_agent_params(env_parameters)
    network = create_memory_many_centers(p, env_parameters, learning_rate=0.01)
    assert network.n_kernels() == p.n_kernels_y * p.n_kernels_speed


def test_create_memory_many_centers_kernel_centers_cover_y_and_spd_space(env_parameters):
    from src.chapters.ch11.domain.environment.radial_basis_adapter import as_y_pos, as_spd

    p = new_default_agent_params(env_parameters)
    network = create_memory_many_centers(p, env_parameters, learning_rate=0.01)
    y_positions = {as_y_pos(network.kernels.get(i)) for i in range(network.n_kernels())}
    spd_positions = {as_spd(network.kernels.get(i)) for i in range(network.n_kernels())}
    assert len(y_positions) == p.n_kernels_y
    assert len(spd_positions) == p.n_kernels_speed
    assert min(y_positions) == pytest.approx(env_parameters.y_surface)
    assert max(spd_positions) == pytest.approx(env_parameters.spd_max, abs=1e-2)


# ---------------------------------------------------------------------------
# DependencyFactory -- the single entry point used by every runner
# ---------------------------------------------------------------------------


def test_max_start_spd_constant():
    assert MAX_START_SPD == pytest.approx(-2.0)


def test_produce_wires_a_zero_weight_agent_and_default_environment(env_parameters):
    dependencies = produce(env_parameters, step_horizon=3, n_episodes=50)
    assert dependencies.trainer_parameters.n_steps_horizon == 3
    assert dependencies.trainer_parameters.n_episodes == 50
    assert dependencies.agent.read_critic(dependencies.start_state()) == pytest.approx(0.0, abs=0.0)


def test_produce_training_start_state_supplier_starts_at_max_height_falling(env_parameters):
    """DependencyFactory wires the TRAINING start-state supplier: y
    clipped to (yMax, yMax) (always max height), spd clipped to
    (-spdMax, MAX_START_SPD) (always falling, never rising)."""
    dependencies = produce(env_parameters, step_horizon=3, n_episodes=50)
    for _ in range(50):
        state = dependencies.start_state()
        assert state.y == pytest.approx(env_parameters.y_max, abs=0.0)
        assert -env_parameters.spd_max <= state.spd <= MAX_START_SPD
