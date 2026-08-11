"""Lightweight smoke tests for the ch6 runners.

Java references (C:\\JavaCode\\relexp-java\\src\\run\\java\\ch6, ch6-analysis.md section 3):
* RunnerTrainerStateActionControlAfterEpisodeSplitting -- "the recommended
  starting point" per docs/chapter-06.md.
  ``TrainerDependenciesFactorySplitting.learnPolicySplittingAfterEpis(
  backupHorizon=3, nEpisodes=1000, learningRateStart=0.1)`` ->
  ``TrainerStateActionControlAfterEpisode.of(deps).train()`` -> prints the
  learned memory -> plots (a) state-value heat map, (b) greedy-policy
  grid, (c) three progress-measure line charts (RETURN, TD_ERROR, N_STEPS).
* RunnerStateActionControlDuringEpisodeSplitting -- same problem via
  ``learnPolicySplittingDuringEpis``; same plot triplet. Comparing this
  runner's output against the after-episode one is the chapter's direct
  "update timing" comparison.
* RunnerTrainerStateActionControlAfterEpisodeTreasure /
  RunnerTrainerStateActionControlDuringEpisodeTreasure -- same
  after/during pairing on ``TrainerDependenciesFactoryTreasure.treasure(
  backupHorizon=10, nEpisodes=50_000, learningRateStart=0.1)``; same plot
  triplet (50,000 episodes -- a real training run; smoke tests use far
  fewer).
* RunnerTrainerStatePredictorSplitting -- ``N_EPISODES=200,
  HORIZONS=[1,2,3,4,5], N_SAMPLES=50``. For each horizon, runs N_SAMPLES
  independent ``TrainerStatePredictor`` instances (built via
  ``givenRandomPolicySplitting(horizon, N_EPISODES, 0.1)``), collects
  ``agent.read(StateGrid.of(0,1))`` after training, plots mean+/-std vs.
  backup_horizon as an error band.
* RunnerPlotErrorState10VersusNstepsAndLearningRateSplitting --
  ``N_EPISODES=100, LEARNING_RATES=[0.001,0.01,0.1], N_STEPS=[1..6],
  N_SAMPLES=100``. For each learning rate/horizon pair, runs N_SAMPLES
  independent ``TrainerStateActionControlDuringEpisode`` runs (via
  ``learnPolicySplittingDuringEpis(nSteps, 100, lr)``), records the
  within-run MEAN of the RETURN trajectory, aggregates mean/std across
  samples, plots one error-band line per learning rate (x=backup horizon).
  NOTE (ch6-analysis.md section 3/10): the Java class/file name says
  "State10" but the actually-plotted quantity, and the y-axis label used
  in the Java plot itself, is "Average return" -- a documented Java
  naming inconsistency; the Python module translates the ACTUAL behavior
  (average return vs. horizon/learning-rate), keeping the literal
  filename only for traceability to the Java source.
* RunnerPredictorSplittingAnimation -- Swing-animation-driven, explicitly
  OUT OF SCOPE per CLAUDE.md ("Animations are not required") and
  ch6-analysis.md section 2 -- no Python equivalent expected.

Per this agent's spec ("do not run long book-scale experiments in
ordinary tests... if a runner is difficult to test because parameters are
hard-coded, document this rather than altering production code"), this
file SPECIFIES that each ``run/ch6/runner_*.py`` module exposes a
``main(...)`` whose episode-count/sample-count/horizon-set keywords
default to the Java book-scale values but are overridable, plus a
``show: bool = True`` keyword to suppress the interactive ``plt.show()``
call -- following the exact precedent from
tests/chapters/ch3/test_runner_smoke.py,
tests/chapters/ch4/test_runner_smoke.py, and
tests/chapters/ch5/test_runner_smoke.py.

Return-value contract (a deliberate translation requirement, not a guess
to be silently discarded):
* The four control-trainer runners -> ``(dependencies, trainer, axes)``
  where ``axes`` is the flat list of 5 Matplotlib ``Axes`` (value heat
  map, policy heat map, RETURN chart, TD_ERROR chart, N_STEPS chart).
* ``runner_trainer_state_predictor_splitting.main(...)`` ->
  ``(results, ax)`` where ``results`` is a ``dict[int, list[float]]``
  mapping each backup horizon to its list of per-sample
  ``agent.read(StateGrid.of(0,1))`` values, and ``ax`` is the error-band
  Axes.
* ``runner_plot_error_state10_versus_nsteps_and_learning_rate_splitting.main(...)``
  -> ``(results, ax)`` where ``results`` is a
  ``dict[float, dict[int, list[float]]]`` mapping learning rate -> backup
  horizon -> list of per-sample within-run mean RETURN values, and ``ax``
  is the (legended, multi-series) error-band Axes.

These tests only confirm a SMALL workload runs end-to-end without raising
and produces the expected result shapes/plots -- per ch6-analysis.md they
intentionally avoid exact numeric convergence assertions at runner scale
(that belongs in the dedicated trainer test files, not here).
"""
import importlib

import matplotlib

matplotlib.use("Agg")

import pytest


# ---------------------------------------------------------------------------
# The four control-trainer runners (after/during x splitting/treasure)
# ---------------------------------------------------------------------------

_CONTROL_RUNNER_MODULES = [
    "run.ch6.runner_trainer_state_action_control_after_episode_splitting",
    "run.ch6.runner_state_action_control_during_episode_splitting",
    "run.ch6.runner_trainer_state_action_control_after_episode_treasure",
    "run.ch6.runner_trainer_state_action_control_during_episode_treasure",
]


@pytest.mark.parametrize("module_name", _CONTROL_RUNNER_MODULES)
def test_control_runner_importable(module_name):
    module = importlib.import_module(module_name)
    assert hasattr(module, "main")


@pytest.mark.parametrize("module_name", _CONTROL_RUNNER_MODULES)
def test_control_runner_runs_a_small_workload(module_name):
    module = importlib.import_module(module_name)
    dependencies, trainer, axes = module.main(n_episodes=15, backup_horizon=2, show=False)
    assert len(trainer.recorder.measures_list) == 15
    assert dependencies.agent.get_memory().get_number_of_fitted_state_actions() > 0
    assert len(axes) == 5
    for ax in axes:
        assert ax.figure is not None


# ---------------------------------------------------------------------------
# RunnerTrainerStatePredictorSplitting -- state-value-vs-horizon sweep
# ---------------------------------------------------------------------------


def test_runner_trainer_state_predictor_splitting_importable():
    module = importlib.import_module("run.ch6.runner_trainer_state_predictor_splitting")
    assert hasattr(module, "main")


def test_runner_trainer_state_predictor_splitting_runs_a_small_workload():
    module = importlib.import_module("run.ch6.runner_trainer_state_predictor_splitting")
    results, ax = module.main(n_episodes=20, horizons=(1, 2), n_samples=3, show=False)
    assert set(results.keys()) == {1, 2}
    for horizon, values in results.items():
        assert len(values) == 3
    assert ax.figure is not None
    assert len(ax.lines) == 1  # single series, no legend (ch6-analysis.md section 8)


def test_runner_trainer_state_predictor_splitting_x_axis_is_the_horizon_set():
    module = importlib.import_module("run.ch6.runner_trainer_state_predictor_splitting")
    _results, ax = module.main(n_episodes=20, horizons=(1, 2, 3), n_samples=3, show=False)
    assert list(ax.lines[0].get_xdata()) == pytest.approx([1, 2, 3])


# ---------------------------------------------------------------------------
# RunnerPlotErrorState10VersusNstepsAndLearningRateSplitting -- lr x horizon sweep
# ---------------------------------------------------------------------------


def test_runner_plot_error_state10_versus_nsteps_and_learning_rate_splitting_importable():
    module = importlib.import_module(
        "run.ch6.runner_plot_error_state10_versus_nsteps_and_learning_rate_splitting"
    )
    assert hasattr(module, "main")


def test_runner_plot_error_state10_versus_nsteps_and_learning_rate_splitting_runs_a_small_workload():
    module = importlib.import_module(
        "run.ch6.runner_plot_error_state10_versus_nsteps_and_learning_rate_splitting"
    )
    results, ax = module.main(
        n_episodes=10, learning_rates=(0.01, 0.1), n_steps=(1, 2), n_samples=3, show=False,
    )
    assert set(results.keys()) == {0.01, 0.1}
    for horizon_results in results.values():
        assert set(horizon_results.keys()) == {1, 2}
        for values in horizon_results.values():
            assert len(values) == 3
    assert ax.figure is not None
    assert len(ax.lines) == 2  # one line per learning rate


def test_runner_plot_error_state10_versus_nsteps_and_learning_rate_splitting_shows_a_legend():
    """ch6-analysis.md section 8: SHOW_LEGEND=true, labeled by
    learning-rate value -- unlike the single-series state-predictor sweep,
    which has no legend."""
    module = importlib.import_module(
        "run.ch6.runner_plot_error_state10_versus_nsteps_and_learning_rate_splitting"
    )
    _results, ax = module.main(
        n_episodes=10, learning_rates=(0.01, 0.1), n_steps=(1, 2), n_samples=3, show=False,
    )
    legend = ax.get_legend()
    assert legend is not None
    labels = {t.get_text() for t in legend.get_texts()}
    assert labels == {"0.01", "0.1"}
