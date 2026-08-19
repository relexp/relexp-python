"""Lightweight smoke test for the (non-animation) ch14 runner.

Java reference: chapters.ch14's main runner
(C:\\JavaCode\\relexp-java\\src\\run\\java\\ch14\\RunnerShallowPlannerFittedMemory.java).
``RunnerPongViewer.java`` (a companion Swing socket-viewer process) is
intentionally NOT ported -- animation is not required per CLAUDE.md and
ch14-analysis.md section 2's explicit "do not translate pong_animation /
RunnerPongViewer" call, matching the pattern established for every prior
chapter with animation code (4, 6, 10, 11, 12, 13).

Per CLAUDE.md ("Runner smoke tests should use small workloads where
practical") and the ch8/.../ch13 precedent, the runner's ``main()`` is
assumed to accept small-workload keyword overrides plus a ``show: bool``
flag, following ``run/ch12/runner_pendulum_trainer.py`` /
``run/ch13/runner_searcher_lane.py``'s convention. Since NO production
code exists yet for this chapter (chapter-converter has not run), this
test is EXPECTED to fail/error until that work lands -- normal for
python-test-writer output, not a bug in this test.

The Java runner (ch14-analysis.md section 3) does 4 things in sequence:
1. run the SHALLOW (max_depth=3) executor planner against an UNTRAINED
   (zero-initialized RBF) long memory ("execution_empty_memory"),
2. train the long memory using the DEEPER (max_depth=10) training-time
   planner (``Trainer.train()``, Java's shipped ``.forRunning()`` preset
   is ``max_episodes=500`` -- far too slow for a smoke test per
   ch14-analysis.md section 10, use a drastically smaller override),
3. plot the fitted memory as a heat map,
4. re-run the SAME shallow (max_depth=3) executor planner against the
   NOW-FITTED memory ("execution_fitted_memory").

Two DIFFERENT planner instances are involved (ch14-analysis.md section
3/6) -- the training-time planner (embedded in ``dependencies.planner``)
is never used for the before/after demonstration runs, and the shallow
executor planner is rebuilt fresh for each of the two demo runs. A
faithful runner smoke test should exercise this same before/train/after
structure at reduced scale, not collapse it into a single planner call.

Assumed module path: ``run/ch14/runner_shallow_planner_fitted_memory.py``::

    def main(
        max_episodes: int = 5,
        max_steps_per_episode: int = 2,
        size_mini_batch: int = 5,
        n_fits: int = 1,
        max_size_replay_buffer: int = 50,
        n_trials: int = 3,
        max_steps_per_trial: int = 20,
        depth_executor: int = 3,
        heat_map_resolution: int = 10,
        show: bool = False,
    ) -> tuple:
        ...
        return (dependencies, trainer, recorder_before, recorder_after,
                progress_axes_before, progress_axes_after, memory_ax)

``progress_axes_before``/``progress_axes_after`` are each a list of 2
Axes (N_STEPS, SUM_REWARDS, per ``RecorderPlotter.plotAndSave``'s
``List.of(MeasuresCombLPEnum.N_STEPS, MeasuresCombLPEnum.SUM_REWARDS)``).
"""
import importlib

import matplotlib

matplotlib.use("Agg")


def test_runner_shallow_planner_fitted_memory_importable():
    module = importlib.import_module("run.ch14.runner_shallow_planner_fitted_memory")
    assert hasattr(module, "main")


def test_runner_shallow_planner_fitted_memory_runs_a_small_workload_and_returns_expected_shape():
    module = importlib.import_module("run.ch14.runner_shallow_planner_fitted_memory")

    result = module.main(
        max_episodes=5,
        max_steps_per_episode=2,
        size_mini_batch=5,
        n_fits=1,
        max_size_replay_buffer=50,
        n_trials=3,
        max_steps_per_trial=20,
        depth_executor=3,
        heat_map_resolution=10,
        show=False,
    )
    (dependencies, trainer, recorder_before, recorder_after,
     progress_axes_before, progress_axes_after, memory_ax) = result

    assert dependencies is not None
    assert trainer is not None

    assert recorder_before.is_empty() is False
    assert recorder_after.is_empty() is False

    assert len(progress_axes_before) == 2
    assert len(progress_axes_after) == 2

    assert memory_ax.get_title() == "Memory values"


def test_runner_shallow_planner_fitted_memory_before_and_after_recorders_cover_n_trials():
    module = importlib.import_module("run.ch14.runner_shallow_planner_fitted_memory")

    n_trials = 3
    result = module.main(
        max_episodes=5,
        max_steps_per_episode=2,
        size_mini_batch=5,
        n_fits=1,
        max_size_replay_buffer=50,
        n_trials=n_trials,
        max_steps_per_trial=20,
        depth_executor=3,
        heat_map_resolution=10,
        show=False,
    )
    _dependencies, _trainer, recorder_before, recorder_after, *_rest = result

    from src.chapters.ch14.plotting.measures_comb_lp_enum import MeasuresCombLPEnum
    assert len(recorder_before.trajectory(MeasuresCombLPEnum.N_STEPS)) == n_trials
    assert len(recorder_after.trajectory(MeasuresCombLPEnum.N_STEPS)) == n_trials
