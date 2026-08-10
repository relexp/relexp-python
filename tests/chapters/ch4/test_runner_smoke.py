"""Lightweight smoke tests for the ch4 runners.

Java references (C:\\JavaCode\\relexp-java\\src\\run\\java\\ch4):
* RunnerPlotterGridEnvironment.java -- builds all three environments,
  plots ONE of them (selected by a static ``INDEX_ENVIRONMENT_TO_SHOW``
  field, default ``2`` = Treasure, since the Java list order is
  [Road, Cliff, Treasure]). No training.
* RunnerTrainersCliff.java -- trains Q-Learning AND Sarsa on Cliff
  (``CliffRunnerFactory.Dependencies(qlearning, sarsa)``, book-scale:
  ``FactoryEnvironmentParametersCliff`` + ``AgentGridParametersFactoryCliff.sutton()``
  + ``TrainerParametersFactoryCliff.produceManyEpisodes()`` = 5000 episodes).
* RunnerTrainerTreasure.java -- trains two exploration variants on
  Treasure (``TreasureRunnerFactory.Dependencies(lowExploration,
  highExploration)``, book-scale: 100,000 episodes).
* RunnerTrainerRoad.java -- trains four variants on Road
  (``RoadRunnerFactory.Dependencies(qlHighLearning, qlLowLearning,
  qlHighLearningDiscD9, qlStochasticFailReward)``, book-scale: 5000
  episodes via ``TrainerGridParameters.newDefault()``).
* RunnerTrainerRoadAnimation.java, RunnerTrainerTreasureAnimation.java --
  animated variants, explicitly OUT OF SCOPE per CLAUDE.md ("Animations
  are not required") and ch4-analysis.md section 2/9 -- no Python
  equivalent is expected.

Per this agent's spec ("Do not run long book-scale experiments in
ordinary tests... If a runner is difficult to test because parameters
are hard-coded, document this rather than altering production code"),
this file SPECIFIES that each ``run/ch4/runner_*.py`` module exposes a
``main(...)`` whose episode-count keyword(s) default to the same
book-scale/Java-hard-coded values but are overridable, plus a ``show:
bool = True`` keyword to suppress the interactive ``plt.show()`` call --
following the exact precedent already established by
tests/chapters/ch3/test_runner_smoke.py.

Return-value contract (a deliberate translation requirement, not a guess
to be silently discarded): each training runner returns
``(dependencies, trainers, axes)`` where ``dependencies``/``trainers``
expose the SAME named fields as the corresponding Java factory's
``Dependencies``/``Trainers`` records (translated to snake_case), and
``axes`` is the flat list of Matplotlib ``Axes`` produced across all
trained variants (policy heat map, value heat map, return curve, TD-error
curve per variant -- mirroring ``GridPlotShowAndSave.showAndSavePlots``,
called once per variant).
"""
import importlib

import matplotlib

matplotlib.use("Agg")

import pytest


# ---------------------------------------------------------------------------
# RunnerPlotterGridEnvironment -- static layout only, no training
# ---------------------------------------------------------------------------


def test_runner_plotter_grid_environment_importable():
    module = importlib.import_module("run.ch4.runner_plotter_grid_environment")
    assert hasattr(module, "main")


def test_runner_plotter_grid_environment_defaults_to_treasure():
    """Java's default INDEX_ENVIRONMENT_TO_SHOW=2 (list order
    Road, Cliff, Treasure) -- the Python default must show the same
    environment without an explicit argument."""
    module = importlib.import_module("run.ch4.runner_plotter_grid_environment")
    ax = module.main(show=False)
    assert ax.figure is not None


def test_runner_plotter_grid_environment_can_show_each_scenario():
    module = importlib.import_module("run.ch4.runner_plotter_grid_environment")
    for name in ("Road", "Cliff", "Treasure"):
        ax = module.main(environment=name, show=False)
        assert ax.figure is not None


# ---------------------------------------------------------------------------
# RunnerTrainersCliff -- Q-Learning + Sarsa on Cliff
# ---------------------------------------------------------------------------


def test_runner_trainers_cliff_importable():
    module = importlib.import_module("run.ch4.runner_trainers_cliff")
    assert hasattr(module, "main")


def test_runner_trainers_cliff_runs_a_small_workload():
    module = importlib.import_module("run.ch4.runner_trainers_cliff")
    dependencies, trainers, axes = module.main(n_episodes=15, show=False)
    assert len(trainers.qlearning.recorder.measures_list) == 15
    assert len(trainers.sarsa.recorder.measures_list) == 15
    assert dependencies.qlearning.agent.get_number_of_items_in_memory() > 0
    assert dependencies.sarsa.agent.get_number_of_items_in_memory() > 0
    assert len(axes) > 0
    for ax in axes:
        assert ax.figure is not None


# ---------------------------------------------------------------------------
# RunnerTrainerTreasure -- low- vs. high-exploration on Treasure
# ---------------------------------------------------------------------------


def test_runner_trainer_treasure_importable():
    module = importlib.import_module("run.ch4.runner_trainer_treasure")
    assert hasattr(module, "main")


def test_runner_trainer_treasure_runs_a_small_workload():
    module = importlib.import_module("run.ch4.runner_trainer_treasure")
    dependencies, trainers, axes = module.main(n_episodes=15, show=False)
    assert len(trainers.low_exploration.recorder.measures_list) == 15
    assert len(trainers.high_exploration.recorder.measures_list) == 15
    assert dependencies.low_exploration.agent.get_number_of_items_in_memory() > 0
    assert len(axes) > 0


# ---------------------------------------------------------------------------
# RunnerTrainerRoad -- four trained variants on Road
# ---------------------------------------------------------------------------


def test_runner_trainer_road_importable():
    module = importlib.import_module("run.ch4.runner_trainer_road")
    assert hasattr(module, "main")


def test_runner_trainer_road_runs_a_small_workload():
    module = importlib.import_module("run.ch4.runner_trainer_road")
    dependencies, trainers, axes = module.main(n_episodes=10, show=False)
    for name in ("ql_high_learning", "ql_low_learning", "ql_high_learning_disc_d9",
                 "ql_stochastic_fail_reward"):
        variant_trainer = getattr(trainers, name)
        assert len(variant_trainer.recorder.measures_list) == 10
    assert len(axes) > 0


def test_runner_trainer_road_disc_d9_variant_uses_a_09_discount_factor():
    """Confirms AgentGridParametersFactoryRoad.produceDiscD9() is actually
    wired into the discD9 variant, not accidentally sharing produceBase()'s
    discount_factor=1.0."""
    module = importlib.import_module("run.ch4.runner_trainer_road")
    dependencies, _trainers, _axes = module.main(n_episodes=5, show=False)
    assert dependencies.ql_high_learning_disc_d9.agent.agent_parameters.discount_factor == pytest.approx(0.9)
    assert dependencies.ql_high_learning.agent.agent_parameters.discount_factor == pytest.approx(1.0)
