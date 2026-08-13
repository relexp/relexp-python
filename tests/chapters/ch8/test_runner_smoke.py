"""Lightweight smoke test for the ch8 runner.

Java reference: RunnerTrainerParking.java
(C:\\JavaCode\\relexp-java\\src\\run\\java\\ch8\\RunnerTrainerParking.java) --
the sole runnable example for this chapter: builds
``forRunning()``-scale parameters (``fee_charging=2`` or ``3``), trains
via ``TrainerParking.of(dependencies).train()``, then produces three plot
outputs (training-evolution curves, action/value heat maps, accept-
advantage curve).

Per this agent's spec ("Do not run long book-scale experiments in
ordinary tests" / CLAUDE.md "Runner smoke tests should use small
workloads where practical") and ch8-analysis.md section 10's note that
this chapter has NO lightweight ``TrainerParametersFactory.forTest()``
counterpart, ``run.ch8.runner_trainer_parking.main(...)`` is expected to
accept a ``max_steps`` override (unlike Java's hard-coded
``ParkingParametersFactory.forRunning()``) so this test can run a small
workload instead of the book-scale 100,000-step run exercised separately
(at full scale, deliberately) by test_correct_policy_when_trained.py.

If the converter finds ``max_steps`` hard-coded and impractical to
override without changing runner semantics, that should be documented in
ch8-test-notes.md rather than silently working around it.
"""
import importlib

import matplotlib

matplotlib.use("Agg")

import pytest


def test_runner_importable():
    module = importlib.import_module("run.ch8.runner_trainer_parking")
    assert hasattr(module, "main")


def test_runner_runs_a_small_workload():
    module = importlib.import_module("run.ch8.runner_trainer_parking")
    dependencies, trainer, axes = module.main(max_steps=200, fee_charging=2.0, show=False)

    # max_steps + 1 total steps, per ch8-analysis.md section 6 point 4's
    # documented off-by-one loop-termination behavior.
    assert len(trainer.recorder.measures_list) == 201
    assert dependencies.agent.memory.get_number_of_fitted_state_actions() > 0
    assert len(axes) > 0
    for ax in axes:
        assert ax.figure is not None


def test_runner_produces_the_expected_plot_set():
    """ch8-analysis.md section 3: training-evolution curves (REWARD_AVG +
    NOCCUP_AVG), action heat map, value heat map, accept-advantage curve
    -- 5 axes total."""
    module = importlib.import_module("run.ch8.runner_trainer_parking")
    _dependencies, _trainer, axes = module.main(max_steps=200, fee_charging=2.0, show=False)
    assert len(axes) == 5


def test_runner_respects_the_requested_fee_charging():
    module = importlib.import_module("run.ch8.runner_trainer_parking")
    dependencies, _trainer, _axes = module.main(max_steps=50, fee_charging=3.0, show=False)
    assert dependencies.environment.parameters.fee_charging == pytest.approx(3.0)
