"""Lightweight smoke tests for the (non-animation) ch12 runners.

Java references (C:\\JavaCode\\relexp-java\\src\\run\\java\\ch12\\):
RunnerBanditValueTrainer.java, RunnerPendulumSimulation.java,
RunnerPendulumTrainer.java. (``RunnerPendulumAnimation.java`` is skipped
-- animation is not required per CLAUDE.md and ch12-analysis.md section
2.)

Per CLAUDE.md ("Runner smoke tests should use small workloads where
practical") and ch8/ch9/ch10/ch11 precedent, every runner ``main()``
below is assumed to accept small-workload keyword overrides plus a
``show: bool`` flag. Since NO production code exists yet for this
chapter (chapter-converter has not run), every test in this file is
EXPECTED to fail/error until that work lands -- that is normal for
python-test-writer output, not a bug in these tests.

Assumed ``run/ch12/`` module names and ``main()`` signatures are
documented per runner below.
"""
import importlib

import matplotlib

matplotlib.use("Agg")

import pytest


# ---------------------------------------------------------------------------
# runner_bandit_value_trainer -- RunnerBanditValueTrainer.java
# main(n_epochs=2000, learning_rate=0.01, batch_size=1,
#      n_windows_filtering=10, show=True) -> (trainer, axes)
# axes: [loss_ax, value_left_ax, value_right_ax] (all filtered error-band
# charts, ch12-analysis.md section 3/8).
# ---------------------------------------------------------------------------


def test_runner_bandit_value_trainer_importable():
    module = importlib.import_module("run.ch12.runner_bandit_value_trainer")
    assert hasattr(module, "main")


def test_runner_bandit_value_trainer_runs_a_small_workload():
    module = importlib.import_module("run.ch12.runner_bandit_value_trainer")
    trainer, axes = module.main(n_epochs=50, show=False)
    assert trainer.recorder.size() == 50
    assert len(axes) == 3


def test_runner_bandit_value_trainer_charts_are_labeled_episode_on_x():
    module = importlib.import_module("run.ch12.runner_bandit_value_trainer")
    _trainer, axes = module.main(n_epochs=50, show=False)
    for ax in axes:
        assert ax.get_xlabel() == "Episode"


# ---------------------------------------------------------------------------
# runner_pendulum_simulation -- RunnerPendulumSimulation.java
# main(n_steps=150, n_steps_between_recording=10, show=True) -> ax
# Pure physics/plot sanity check, NO learning -- a fixed bang-bang
# controller (CCW once angle exceeds 20% of angle_max, else N).
# ---------------------------------------------------------------------------


def test_runner_pendulum_simulation_importable():
    module = importlib.import_module("run.ch12.runner_pendulum_simulation")
    assert hasattr(module, "main")


def test_runner_pendulum_simulation_plots_three_lines_with_correct_labels():
    module = importlib.import_module("run.ch12.runner_pendulum_simulation")
    ax = module.main(n_steps=50, n_steps_between_recording=5, show=False)
    assert len(ax.lines) == 3
    assert ax.get_xlabel() == "Time (s)"
    labels = {line.get_label() for line in ax.lines}
    assert labels == {"Theta (deg)", "Theta. spd. (deg/s)", "Theta. max (deg)"}


def test_runner_pendulum_simulation_max_angle_line_is_constant():
    """The 'Theta. max (deg)' series is a constant reference line at
    angle_max in degrees, not a real trajectory."""
    module = importlib.import_module("run.ch12.runner_pendulum_simulation")
    ax = module.main(n_steps=50, n_steps_between_recording=5, show=False)
    max_line = next(line for line in ax.lines if line.get_label() == "Theta. max (deg)")
    y_data = list(max_line.get_ydata())
    # CORRECTED (chapter-converter, documented per CLAUDE.md): the original
    # draft's `set(pytest.approx(v) for v in y_data)` raises TypeError
    # unconditionally (pytest.approx objects are not hashable), independent
    # of any implementation choice. The meaningful constancy check below
    # (max == min within tolerance) already covers the intended assertion.
    assert max(y_data) == pytest.approx(min(y_data))


# ---------------------------------------------------------------------------
# runner_pendulum_trainer -- RunnerPendulumTrainer.java (the main DQN
# example)
# main(n_episodes=30, size_mini_batch=8, time_max_eval=2,
#      angle_start_eval=0.02, show=False)
#   -> (trainer, dependencies, evaluator, is_fail, progress_axes,
#       action_values_ax, eval_axes, heat_axes)
# Mirrors Java's early-return-without-plotting when the post-training
# evaluation fails (ch12-analysis.md section 3): axes are None when
# is_fail is True. A small angle_start_eval/time_max_eval and a short
# n_episodes keep the workload light; this smoke test tolerates EITHER
# outcome rather than asserting training always succeeds within the small
# budget used here.
# ---------------------------------------------------------------------------


def test_runner_pendulum_trainer_importable():
    module = importlib.import_module("run.ch12.runner_pendulum_trainer")
    assert hasattr(module, "main")


def test_runner_pendulum_trainer_runs_a_small_workload_and_returns_expected_shape():
    module = importlib.import_module("run.ch12.runner_pendulum_trainer")
    result = module.main(n_episodes=20, time_max_eval=1, angle_start_eval=0.02, show=False)
    trainer, dependencies, evaluator, is_fail, progress_axes, action_values_ax, eval_axes, heat_axes = result

    assert trainer is not None
    assert dependencies is not None
    assert evaluator is not None
    assert isinstance(is_fail, bool)

    if is_fail:
        assert progress_axes is None
        assert action_values_ax is None
        assert eval_axes is None
        assert heat_axes is None
    else:
        assert len(progress_axes) == 3
        assert action_values_ax is not None
        assert len(eval_axes) == 3
        assert len(heat_axes) == 2
