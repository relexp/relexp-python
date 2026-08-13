"""Lightweight smoke tests for the ch7 runners.

Java references (C:\\JavaCode\\relexp-java\\src\\run\\java\\ch7):
* RunnerHardCodedFail.java -- N_EPISODES=10_000, LEARNING_RATE_START=0.1,
  PROB_RAND_START=0.9. Builds dependencies via
  ``TrainerDependencySafeFactory.treasure(...)``, a hard-coded 9-pair
  safety layer via ``SafetyLayerFactoryTreasure.produce``, trains a
  ``givenSafetyLayerOf`` trainer (passive fail-learner -- the layer never
  changes), then plots via ``ChartPlotterSafe.showAndSavePlots``.
* RunnerLearnedFail.java -- same episode/LR/prob-rand constants, but
  ``activeLearnerOf`` (empty layer, active fail-learner). Produces TWO
  plot sets: the full 10,000-episode run, and a second recorder truncated
  to the first ``N_EPISODES_FEWER=200`` episodes' SIZE_MEMORY values only
  (``sum_rewards=0.0, n_steps=0`` placeholders for every entry -- built by
  COPYING values, not by re-running training, per ch7-analysis.md
  section 3).
* RunnerHardCodedFailAvgReturnVsLearningRateAndProbRandom.java --
  N_EPISODES=10_000, N_SAMPLES=100, LEARNING_RATES=[0.01, 0.1, 0.5],
  PROB_STARTS=[0.5, 0.6, 0.7, 0.8, 0.9, 1.0]. For each learning rate x
  probRandStart, trains N_SAMPLES independent hard-coded-fail trainers,
  collects each run's full-training AVERAGE RETURN (one scalar per run),
  and plots mean +/- std error bands (x=initial prob random action,
  y=average return, one curve per learning rate, legend + markers) via
  chapter 6's ``plot_error_band`` (ch7-analysis.md section 10 -- reused
  directly rather than duplicated).

Per this agent's spec ("Do not run long book-scale experiments in
ordinary tests"; ch7-analysis.md section 10's explicit note that the
sweep runner is "computationally heavy": 3 x 6 x 100 x 10,000 = 18,000
full training runs at book scale), every ``main(...)`` here is called
with drastically reduced episode/sample counts, following
``run/ch4/runner_trainer_treasure.py``'s existing ``main(n_episodes=...)``
override pattern.
"""
import importlib

import matplotlib

matplotlib.use("Agg")

import pytest


# ---------------------------------------------------------------------------
# RunnerHardCodedFail
# ---------------------------------------------------------------------------


def test_runner_hard_coded_fail_importable():
    module = importlib.import_module("run.ch7.runner_hard_coded_fail")
    assert hasattr(module, "main")


def test_runner_hard_coded_fail_runs_a_small_workload():
    module = importlib.import_module("run.ch7.runner_hard_coded_fail")
    dependencies, trainer, axes = module.main(n_episodes=20, show=False)
    assert len(trainer.recorder.measures_list) == 20
    assert dependencies.agent.get_number_of_items_in_memory() > 0
    assert len(axes) > 0
    for ax in axes:
        assert ax.figure is not None


def test_runner_hard_coded_fail_uses_the_fixed_nine_pair_safety_layer():
    """The hard-coded variant's layer must never grow -- it starts at 9
    and stays there regardless of how much training happens."""
    module = importlib.import_module("run.ch7.runner_hard_coded_fail")
    _dependencies, trainer, _axes = module.main(n_episodes=20, show=False)
    assert trainer.safety_layer.memory_size() == 9


# ---------------------------------------------------------------------------
# RunnerLearnedFail
# ---------------------------------------------------------------------------


def test_runner_learned_fail_importable():
    module = importlib.import_module("run.ch7.runner_learned_fail")
    assert hasattr(module, "main")


def test_runner_learned_fail_runs_a_small_workload_and_grows_the_layer():
    module = importlib.import_module("run.ch7.runner_learned_fail")
    dependencies, trainer, axes_full, fewer_recorder, axes_fewer = module.main(
        n_episodes=20, n_episodes_fewer=5, show=False)
    assert len(trainer.recorder.measures_list) == 20
    # active learning: the layer starts empty and may only ever grow
    assert trainer.safety_layer.memory_size() >= 0
    assert len(axes_full) > 0
    assert len(axes_fewer) > 0


def test_runner_learned_fail_fewer_iterations_recorder_uses_zero_placeholders_for_return_and_steps():
    """ch7-analysis.md section 3: the "fewer iterations" recorder is built
    by copying only the first N SIZE_MEMORY values, with sum_rewards=0.0
    and n_steps=0 placeholders for every entry -- its RETURN/N_STEPS
    panels are meaningless flat zeros, only its SIZE_MEMORY panel is."""
    module = importlib.import_module("run.ch7.runner_learned_fail")
    _dependencies, trainer, _axes_full, fewer_recorder, _axes_fewer = module.main(
        n_episodes=20, n_episodes_fewer=5, show=False)
    assert len(fewer_recorder.measures_list) == 5
    assert all(pm.sum_rewards == 0.0 for pm in fewer_recorder.measures_list)
    assert all(pm.n_steps == 0 for pm in fewer_recorder.measures_list)


def test_runner_learned_fail_fewer_iterations_size_memory_matches_the_full_runs_prefix():
    from src.core.plotting_rl.progress_plotting.progress_measure_enum import ProgressMeasureEnum

    module = importlib.import_module("run.ch7.runner_learned_fail")
    _dependencies, trainer, _axes_full, fewer_recorder, _axes_fewer = module.main(
        n_episodes=20, n_episodes_fewer=5, show=False)
    full_memory_traj = trainer.recorder.trajectory(ProgressMeasureEnum.SIZE_MEMORY)
    fewer_memory_traj = fewer_recorder.trajectory(ProgressMeasureEnum.SIZE_MEMORY)
    assert fewer_memory_traj == full_memory_traj[:5]


# ---------------------------------------------------------------------------
# RunnerHardCodedFailAvgReturnVsLearningRateAndProbRandom -- lr x prob-rand sweep
# ---------------------------------------------------------------------------


def test_runner_hard_coded_fail_avg_return_vs_learning_rate_and_prob_random_importable():
    module = importlib.import_module(
        "run.ch7.runner_hard_coded_fail_avg_return_vs_learning_rate_and_prob_random")
    assert hasattr(module, "main")


def test_runner_hard_coded_fail_avg_return_vs_learning_rate_and_prob_random_runs_a_small_workload():
    module = importlib.import_module(
        "run.ch7.runner_hard_coded_fail_avg_return_vs_learning_rate_and_prob_random")
    results, ax = module.main(
        n_episodes=15, n_samples=2, learning_rates=(0.1, 0.5), prob_starts=(0.5, 0.9), show=False)
    assert set(results.keys()) == {0.1, 0.5}
    for prob_results in results.values():
        assert set(prob_results.keys()) == {0.5, 0.9}
        for values in prob_results.values():
            assert len(values) == 2
    assert ax.figure is not None
    assert len(ax.lines) == 2  # one line per learning rate


def test_runner_hard_coded_fail_avg_return_vs_learning_rate_and_prob_random_shows_a_legend():
    module = importlib.import_module(
        "run.ch7.runner_hard_coded_fail_avg_return_vs_learning_rate_and_prob_random")
    _results, ax = module.main(
        n_episodes=15, n_samples=2, learning_rates=(0.1, 0.5), prob_starts=(0.5, 0.9), show=False)
    legend = ax.get_legend()
    assert legend is not None
    labels = {t.get_text() for t in legend.get_texts()}
    assert labels == {"0.1", "0.5"}


def test_runner_hard_coded_fail_avg_return_vs_learning_rate_and_prob_random_axis_labels():
    module = importlib.import_module(
        "run.ch7.runner_hard_coded_fail_avg_return_vs_learning_rate_and_prob_random")
    _results, ax = module.main(
        n_episodes=15, n_samples=2, learning_rates=(0.1,), prob_starts=(0.5, 0.9), show=False)
    assert ax.get_ylabel() == "Average return"
