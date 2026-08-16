"""Lightweight smoke tests for the four (non-animation) ch11 runners.

Java references (C:\\JavaCode\\relexp-java\\src\\run\\java\\ch11\\):
RunnerTrainerLunarMultiStep.java, RunnerStepHorizonEvaluator.java,
RunnerAccelerationVsActionPlotter.java, RunnerKernelsPlotter.java.
(``RunnerTrainerLunarAnimation.java`` is skipped -- animation is not
required per CLAUDE.md and ch11-analysis.md section 2.)

Per CLAUDE.md ("Runner smoke tests should use small workloads where
practical") every runner ``main()`` below is assumed -- per ch8/ch9/ch10
precedent -- to accept small-workload keyword overrides plus a
``show: bool`` flag, rather than reproducing Java's hard-coded
``N_EPISODES = 10_000`` / ``N_EPISODES = 5000`` constants. If
chapter-converter finds any of these impractical to override, that
should be documented in ch11-test-notes.md rather than silently worked
around.

Assumed ``run/ch11/`` module names and ``main()`` signatures are
documented per runner below.
"""
import importlib

import matplotlib

matplotlib.use("Agg")

import pytest


# ---------------------------------------------------------------------------
# runner_trainer_lunar_multi_step -- RunnerTrainerLunarMultiStep.java
# main(step_horizon=5, n_episodes=10_000, n_evals=100, show=True)
#   -> (trainer, progress_axes, heat_axes, fraction_fails, sim_axes)
# progress_axes: 4 filtered training-progress line charts (RETURN,
# STD_ACTOR, TD_BEST_ACTION, GRADIENT_ACTOR_MEAN); heat_axes: 3 heat maps
# (Force, Acceleration, Value); fraction_fails: evaluation over
# n_evals non-exploring episodes using a DIFFERENT (evaluation) start
# state supplier (spd in [-spdMax, 0], not training's [-spdMax, -2]);
# sim_axes: 3 fixed single-episode simulation plots at
# (startHeight, startSpd) = (2,1), (5,-1), (5,-4).
# ---------------------------------------------------------------------------


def test_runner_trainer_lunar_multi_step_importable():
    module = importlib.import_module("run.ch11.runner_trainer_lunar_multi_step")
    assert hasattr(module, "main")


def test_runner_trainer_lunar_multi_step_runs_a_small_workload():
    from src.core.plotting_rl.progress_plotting.progress_measure_enum import ProgressMeasureEnum

    module = importlib.import_module("run.ch11.runner_trainer_lunar_multi_step")
    trainer, progress_axes, heat_axes, fraction_fails, sim_axes = module.main(
        step_horizon=2, n_episodes=5, n_evals=3, show=False)
    assert len(trainer.recorder.trajectory(ProgressMeasureEnum.RETURN)) == 5
    assert len(progress_axes) == 4
    assert len(heat_axes) == 3
    assert 0.0 <= fraction_fails <= 1.0
    assert len(sim_axes) == 3


def test_runner_trainer_lunar_multi_step_progress_axes_labeled_episode():
    module = importlib.import_module("run.ch11.runner_trainer_lunar_multi_step")
    _trainer, progress_axes, _heat_axes, _f, _sim = module.main(
        step_horizon=2, n_episodes=5, n_evals=3, show=False)
    for ax in progress_axes:
        assert ax.get_xlabel() == "Episode"


# ---------------------------------------------------------------------------
# runner_step_horizon_evaluator -- RunnerStepHorizonEvaluator.java
# main(n_episodes=5000, n_evals_per_n=10, n_max=20, show=True)
#   -> (results_by_n_steps, ax)
# results_by_n_steps: {n_steps: [n_evals_per_n average-return values]},
# one independently-trained agent's average return over its ENTIRE
# training trajectory per repeat (not just final episodes).
# ---------------------------------------------------------------------------


def test_runner_step_horizon_evaluator_importable():
    module = importlib.import_module("run.ch11.runner_step_horizon_evaluator")
    assert hasattr(module, "main")


def test_runner_step_horizon_evaluator_runs_a_small_workload():
    module = importlib.import_module("run.ch11.runner_step_horizon_evaluator")
    results, ax = module.main(n_episodes=5, n_evals_per_n=1, n_max=2, show=False)
    assert set(results.keys()) == {1, 2}
    assert len(results[1]) == 1
    assert len(results[2]) == 1
    assert ax.get_xlabel() == "N - Step horizon"
    assert ax.get_ylabel() == "Average return"


# ---------------------------------------------------------------------------
# runner_acceleration_vs_action_plotter -- RunnerAccelerationVsActionPlotter.java
# main(start=-1000, end=3000, step=100, show=True) -> ax
# Pure physics visualization -- no agent/training involved. Forces in
# NEWTONS on the x-axis (converted to kN before calling `acceleration`).
# ---------------------------------------------------------------------------


def test_runner_acceleration_vs_action_plotter_importable():
    module = importlib.import_module("run.ch11.runner_acceleration_vs_action_plotter")
    assert hasattr(module, "main")


def test_runner_acceleration_vs_action_plotter_plots_one_line_with_correct_labels():
    module = importlib.import_module("run.ch11.runner_acceleration_vs_action_plotter")
    ax = module.main(start=-1000, end=3000, step=500, show=False)
    assert len(ax.lines) == 1
    assert ax.get_xlabel() == "Force (N)"
    assert ax.get_ylabel() == "Acc. (m/s2)"


def test_runner_acceleration_vs_action_plotter_data_matches_environment_directly():
    module = importlib.import_module("run.ch11.runner_acceleration_vs_action_plotter")
    ax = module.main(start=-1000, end=3000, step=500, show=False)

    from src.chapters.ch11.domain.environment.environment_lunar import EnvironmentLunar, force_in_kilo_newton
    from src.chapters.ch11.factory.lunar_env_params_factory import produce_default

    environment = EnvironmentLunar.of(produce_default())
    line = ax.lines[0]
    x_data = list(line.get_xdata())
    y_data = list(line.get_ydata())
    expected_first = environment.acceleration(force_in_kilo_newton(x_data[0]))
    expected_last = environment.acceleration(force_in_kilo_newton(x_data[-1]))
    assert y_data[0] == pytest.approx(expected_first, rel=1e-6)
    assert y_data[-1] == pytest.approx(expected_last, rel=1e-6)


# ---------------------------------------------------------------------------
# runner_kernels_plotter -- RunnerKernelsPlotter.java
# main(show=True) -> ax  (scatter of the critic's kernel-grid centers --
# x=Speed (m/s), y=Position (m); uses DependencyFactory.produce(ep,0,0),
# a "dummy" step_horizon/n_episodes, since the kernel grid is fixed at
# construction and never trained -- ch11-analysis.md section 10)
# ---------------------------------------------------------------------------


def test_runner_kernels_plotter_importable():
    module = importlib.import_module("run.ch11.runner_kernels_plotter")
    assert hasattr(module, "main")


def test_runner_kernels_plotter_scatters_the_full_regular_grid():
    module = importlib.import_module("run.ch11.runner_kernels_plotter")
    ax = module.main(show=False)
    assert ax.get_xlabel() == "Speed (m/s)"
    assert ax.get_ylabel() == "Position (m)"
    collections = ax.collections
    assert len(collections) == 1
    n_points = len(collections[0].get_offsets())
    assert n_points == 36  # default 6x6 kernel grid
