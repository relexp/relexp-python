"""Lightweight smoke tests for the three (non-animation) ch10 runners.

Java references (C:\\JavaCode\\relexp-java\\src\\run\\java\\ch10\\):
RunnerTrainerBandit.java, RunnerTrainerCannon.java,
RunnerCannonDistancePlotter.java.
(RunnerTrainerBanditAnimation.java/RunnerTrainerCannonAnimation.java are
skipped -- animations are not required per CLAUDE.md and
ch10-analysis.md section 2.)

Per CLAUDE.md ("Runner smoke tests should use small workloads where
practical") and this agent's spec, every runner ``main()`` below is
assumed -- per ch8/ch9 precedent -- to accept small-workload keyword
overrides plus a ``show: bool`` flag. If chapter-converter finds any of
these hard-coded and impractical to override, that should be documented
in ch10-test-notes.md rather than silently worked around.

Assumed ``run/ch10/`` module names and ``main()`` signatures/returns are
documented per runner below.
"""
import importlib
import math

import matplotlib

matplotlib.use("Agg")

import pytest


# ---------------------------------------------------------------------------
# runner_trainer_bandit -- RunnerTrainerBandit.java
# main(n_episodes=100, learning_rate=0.9, n_windows_filtering=10,
#      show=True) -> (trainer, axes)
# axes: [sum_rewards_ax (filtered), prob_left_ax (unfiltered),
#        grad_log_left_ax (unfiltered)] -- ch10-analysis.md section 8's
# chart 1 (SUMREWARDS, filtered) and chart 2 (PROBLEFT + GRADLOGLEFT,
# unfiltered, each its own chart per ErrorBandPlotterBandit.plotAndSave's
# one-chart-per-measure shape).
# NOTE: unlike Java (fixed IS_MANY_EPIS switch between two hard-coded
# trainer-parameter factories), n_episodes/learning_rate are exposed
# directly for testability, per ch8/ch9 precedent; the Python runner does
# not reproduce any save-path behavior since it returns Axes.
# ---------------------------------------------------------------------------


def test_runner_trainer_bandit_importable():
    module = importlib.import_module("run.ch10.runner_trainer_bandit")
    assert hasattr(module, "main")


def test_runner_trainer_bandit_runs_a_small_workload():
    module = importlib.import_module("run.ch10.runner_trainer_bandit")
    trainer, axes = module.main(n_episodes=30, show=False)
    assert trainer.recorder.size() == 30
    assert len(axes) == 3


def test_runner_trainer_bandit_charts_are_labeled_episode_on_x():
    module = importlib.import_module("run.ch10.runner_trainer_bandit")
    _trainer, axes = module.main(n_episodes=30, show=False)
    for ax in axes:
        assert ax.get_xlabel() == "Episode"


def test_runner_trainer_bandit_learns_to_prefer_left():
    """High learning rate + few episodes (Java's default IS_MANY_EPIS =
    false path) should already show a strong shift toward LEFT, since
    veryHighLeftProbability's environment pays out mostly on LEFT."""
    module = importlib.import_module("run.ch10.runner_trainer_bandit")
    trainer, _axes = module.main(n_episodes=100, learning_rate=0.9, show=False)
    probs = trainer.dependencies.agent.action_probabilities()
    assert probs[0] > 0.6


# ---------------------------------------------------------------------------
# runner_trainer_cannon -- RunnerTrainerCannon.java
# main(n_episodes=10000, clip=True, n_windows_filtering=10, show=True)
#   -> (trainer, axes)
# axes: [return_minus_base, base, angle, distance, mean, std]  (all
# filtered, 6 charts total -- ch10-analysis.md section 3/8)
# ---------------------------------------------------------------------------


def test_runner_trainer_cannon_importable():
    module = importlib.import_module("run.ch10.runner_trainer_cannon")
    assert hasattr(module, "main")


def test_runner_trainer_cannon_runs_a_small_workload():
    module = importlib.import_module("run.ch10.runner_trainer_cannon")
    trainer, axes = module.main(n_episodes=15, show=False)
    assert trainer.recorder.size() == 15
    assert len(axes) == 6


def test_runner_trainer_cannon_charts_are_labeled_episode_on_x():
    module = importlib.import_module("run.ch10.runner_trainer_cannon")
    _trainer, axes = module.main(n_episodes=15, show=False)
    for ax in axes:
        assert ax.get_xlabel() == "Episode"


def test_runner_trainer_cannon_mean_and_std_charts_are_in_degrees():
    module = importlib.import_module("run.ch10.runner_trainer_cannon")
    _trainer, axes = module.main(n_episodes=15, show=False)
    mean_ax, std_ax = axes[4], axes[5]
    assert "Degrees" in mean_ax.get_ylabel()
    assert "Degrees" in std_ax.get_ylabel()


# ---------------------------------------------------------------------------
# runner_cannon_distance_plotter -- RunnerCannonDistancePlotter.java
# main(n_points=100, show=True) -> ax  (single line: angle in degrees
# 0-90 vs. resulting distance; no agent/training involved)
# NOTE (ch10-analysis.md sections 3/9/10, confirmed Java inconsistency,
# matches docs/chapter-10.md's own note): Java saves this chart under
# ConfigFactory.pathPicsConfig().ch11() -- chapter 11's picture folder --
# even though it only uses chapter 10 code. The Python runner must NOT
# reproduce that cross-chapter path mix-up; no assertion here depends on
# any save path since Python plotting returns Axes by default.
# ---------------------------------------------------------------------------


def test_runner_cannon_distance_plotter_importable():
    module = importlib.import_module("run.ch10.runner_cannon_distance_plotter")
    assert hasattr(module, "main")


def test_runner_cannon_distance_plotter_plots_one_line_with_correct_labels():
    module = importlib.import_module("run.ch10.runner_cannon_distance_plotter")
    ax = module.main(n_points=20, show=False)
    assert len(ax.lines) == 1
    assert ax.get_xlabel() == "Angle (Degrees)"
    assert ax.get_ylabel() == "Distance (m)"


def test_runner_cannon_distance_plotter_data_matches_environment_directly():
    module = importlib.import_module("run.ch10.runner_cannon_distance_plotter")
    ax = module.main(n_points=20, show=False)
    line = ax.lines[0]
    x_data = list(line.get_xdata())
    y_data = list(line.get_ydata())
    assert len(x_data) == 20
    assert x_data[0] == pytest.approx(0.0, abs=1e-6)
    assert x_data[-1] == pytest.approx(90.0, abs=1e-6)

    from src.chapters.ch10.cannon.domain.environment.environment_cannon import EnvironmentCannon
    from src.chapters.ch10.factory.factory_environment_parameters_cannon import create_default

    environment = EnvironmentCannon.of(create_default())
    expected_first = environment.step(math.radians(x_data[0])).distance
    expected_last = environment.step(math.radians(x_data[-1])).distance
    assert y_data[0] == pytest.approx(expected_first, rel=1e-6)
    assert y_data[-1] == pytest.approx(expected_last, rel=1e-6)
