"""Tests for chapters.ch10.cannon.domain.trainer.TrainerCannon.

Java reference: chapters.ch10.cannon.domain.trainer.TrainerCannon
(C:\\JavaCode\\relexp-java\\src\\main\\java\\chapters\\ch10\\cannon\\domain\\trainer\\TrainerCannon.java),
translated from
C:\\JavaCode\\relexp-java\\src\\test\\java\\chapters\\ch10\\TestTrainerCannon.java.

The episode loop (ch10-analysis.md sections 3/6), CRITICAL ordering:

    base = 0
    for i in range(n_episodes):
        experience  = generate one step
        return_at_t = experience.reward
        lr          = learning_rate_decay.calc_out(i)          # decaying lr
        grad_log    = grad_log_calculator.grad_log(action, mean_and_std)  # PRE-UPDATE mean/std
        record(return_at_t - base, base, experience, grad_log, mean_and_std)  # PRE-UPDATE values
        update_agent_memory(lr, return_at_t - base, grad_log)  # baseline-subtracted return
        base = base + lr * (return_at_t - base)                # baseline update AFTER, same lr

This is the chapter's only end-to-end cannon regression test and its
most expensive to run (10,000 episodes) -- ported with the same
tolerance/episode-count/fixture as Java's TestTrainerCannon, plus a
smaller-nEpisodes smoke variant per CLAUDE.md's "small workloads where
practical" guidance for the additional deterministic ordering test.

Assumed module paths:
``src/chapters/ch10/cannon/domain/trainer/trainer_cannon.py`` -- class
``TrainerCannon`` with ``.of(dependencies)``, ``.train()``, public
``.dependencies``/``.recorder`` attributes.
``src/chapters/ch10/cannon/domain/trainer/trainer_dependencies_cannon.py``
-- ``TrainerDependenciesCannon.of(environment, agent, parameters)``.
"""
import math

import pytest

from src.chapters.ch10.cannon.domain.agent.agent_cannon import AgentCannon
from src.chapters.ch10.cannon.domain.environment.environment_cannon import EnvironmentCannon
from src.chapters.ch10.cannon.domain.trainer.trainer_cannon import TrainerCannon
from src.chapters.ch10.cannon.domain.trainer.trainer_dependencies_cannon import (
    TrainerDependenciesCannon,
)
from src.chapters.ch10.factory.factory_agent_parameters_cannon import for_running, no_clipping
from src.chapters.ch10.factory.factory_environment_parameters_cannon import create_default
from src.chapters.ch10.factory.factory_trainer_parameters_cannon import for_running as trainer_for_running
from src.chapters.ch10.cannon.domain.trainer.trainer_parameters_cannon import TrainerParametersCannon

TOL_ANGLE_RAD = 1e-1


def test_when_training_then_correct():
    """Full-scale port of TestTrainerCannon.java: 10,000 episodes, forRunning()
    agent (clipped to 0-45deg). After training, recorder size equals
    nEpisodes and the learned mean angle converges toward ~32deg -- the
    documented optimum for createDefault()'s 800m-target/300m/s/
    1e-5-wind-coefficient ballistic setup. This is the chapter's most
    expensive test (matches Java's own TestTrainerCannon, which also
    trains for the full 10,000 episodes; no lighter-weight Java fixture
    exists for this convergence check). See
    test_recorder_size_equals_n_episodes_small_workload below for a
    cheap smoke-scale variant of the shape check alone."""
    par_env = create_default()
    environment = EnvironmentCannon.of(par_env)
    par_agent = for_running()
    agent = AgentCannon.of(par_agent)
    par_trainer = trainer_for_running()
    dependencies = TrainerDependenciesCannon.of(environment, agent, par_trainer)
    trainer = TrainerCannon.of(dependencies)

    trainer.train()

    exp_angle_rad = math.radians(32)
    exp_angle_mean_rad = dependencies.agent.mean_and_std().mean
    assert trainer.recorder.size() == par_trainer.n_episodes
    assert exp_angle_mean_rad == pytest.approx(exp_angle_rad, abs=TOL_ANGLE_RAD)


def test_recorder_size_equals_n_episodes_small_workload():
    """Cheap smoke variant of the above, for ordinary (non-slow) test
    runs -- just the recorder-size invariant, not convergence."""
    par_env = create_default()
    environment = EnvironmentCannon.of(par_env)
    par_agent = for_running()
    agent = AgentCannon.of(par_agent)
    par_trainer = TrainerParametersCannon(
        denom_min_grad_log=1e-3, n_episodes=25, learning_rate_start=1e-3, learning_rate_end=1e-4)
    dependencies = TrainerDependenciesCannon.of(environment, agent, par_trainer)
    trainer = TrainerCannon.of(dependencies)
    trainer.train()
    assert trainer.recorder.size() == 25


def test_baseline_and_memory_update_ordering_matches_the_documented_algorithm():
    """RL correctness (ch10-analysis.md sections 6/10's most heavily
    flagged risk): the baseline `base` must be updated AFTER the policy
    memory update, using the PRE-update `return_at_t - base` and the
    SAME per-episode decayed learning rate as the policy update -- not
    before, and not with a separately-scheduled baseline rate.

    EnvironmentCannon.step is fully deterministic (no randomness --
    ch10-analysis.md section 6); only AgentCannon.choose_action is
    stochastic (Gaussian sample). Monkeypatching choose_action to return
    a fixed action sequence therefore makes the ENTIRE trainer loop
    deterministic, letting this test hand-drive an independent reference
    implementation of the documented algorithm and compare it,
    element-wise, against the real TrainerCannon over several episodes.
    """
    par_env = create_default()
    environment = EnvironmentCannon.of(par_env)
    par_agent = no_clipping(0.3, 0.15)  # no clipping -- isolates the update-ordering logic
    agent = AgentCannon.of(par_agent)
    par_trainer = TrainerParametersCannon(
        denom_min_grad_log=1e-5, n_episodes=4, learning_rate_start=0.05, learning_rate_end=0.05)
    dependencies = TrainerDependenciesCannon.of(environment, agent, par_trainer)
    trainer = TrainerCannon.of(dependencies)

    fixed_actions = [0.30, 0.32, 0.28, 0.31]
    action_iter = iter(fixed_actions)
    dependencies.agent.choose_action = lambda: next(action_iter)

    trainer.train()

    # --- independent reference computation, following ch10-analysis.md
    # section 6's pseudocode literally ---
    kp, v0, g, target = (par_env.wind_resistance_coefficient, par_env.speed_init,
                          par_env.constant_of_gravity, par_env.distance_target)
    denom_min = par_trainer.denom_min_grad_log
    lr = par_trainer.learning_rate_start  # constant here (start == end)

    z_mean, z_std = 0.3, math.log(0.15)
    base = 0.0
    expected_return_minus_base = []
    expected_base = []
    expected_mean = []
    for action in fixed_actions:
        mean, std = z_mean, math.exp(z_std)
        v0_sqr = v0 ** 2
        d = (1 - kp * v0_sqr) * v0_sqr * math.sin(2 * action) / g
        reward = -abs(d - target)
        return_at_t = reward

        denom = max(std ** 2, denom_min)
        grad_mean = (action - mean) / denom
        grad_log_std = (action - mean) ** 2 / denom - 1

        g_minus_base = return_at_t - base
        expected_return_minus_base.append(g_minus_base)
        expected_base.append(base)
        expected_mean.append(mean)

        # policy-memory update uses the baseline-subtracted return
        z_mean = z_mean + grad_mean * (lr * g_minus_base)
        z_std = z_std + grad_log_std * (lr * g_minus_base)

        # baseline update happens AFTER, with the SAME lr and the
        # PRE-update (return_at_t - base)
        base = base + lr * g_minus_base

    from src.chapters.ch10.plotting.measures_cannon_enum import MeasuresCannonEnum

    recorded_return_minus_base = trainer.recorder.trajectory(MeasuresCannonEnum.RETURN_MINUS_BASE)
    recorded_base = trainer.recorder.trajectory(MeasuresCannonEnum.BASE)

    assert recorded_return_minus_base == pytest.approx(expected_return_minus_base, abs=1e-9)
    assert recorded_base == pytest.approx(expected_base, abs=1e-9)
    assert dependencies.agent.mean_and_std().mean == pytest.approx(z_mean, abs=1e-9)
    assert math.log(dependencies.agent.mean_and_std().std) == pytest.approx(z_std, abs=1e-9)
