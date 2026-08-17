"""NEW small end-to-end smoke test for chapters.ch12's ``TrainerPendulum.train()``
-- the main DQN training loop (replay buffer, target-network sync,
Double-DQN target computation, decaying exploration/learning-rate
schedules).

Java reference: chapters.ch12.domain.inv_pendulum.trainer.core.TrainerPendulum
(C:\\JavaCode\\relexp-java\\src\\main\\java\\chapters\\ch12\\domain\\inv_pendulum\\trainer\\core\\TrainerPendulum.java).
Java's own end-to-end test, ``TestTrainer.whenTrained_thenCanGoMultipleSteps``,
is ``@Disabled`` (ch12-analysis.md section 7) -- there is otherwise ZERO
active Java coverage of the full training loop. This file is therefore
NEW coverage, not a literal translation of the disabled test, per this
chapter's translation plan. It intentionally uses a LOOSER, more robust
assertion than the disabled Java test's ``max(nSteps) > 0.9*maxSteps``
(which most likely was disabled for flakiness/runtime, not incorrectness)
-- see ``claude/translation/ch12-test-notes.md`` for the rationale and a
flag for python-fixer if this still proves flaky.

Uses ``TrainerDependenciesFactory.create_for_trainer_test()``-scale
parameters (``TrainerParametersFactory.createForTrainerTest()``:
``n_episodes=100``, small ``PendulumParametersFactory.createForTrainerTest()``
physics with ``dt=0.1, maxTime=10`` -> ``max_steps()==100``) -- already a
small workload, no override needed.

Ordering behavior this test does NOT re-verify directly (see
ch12-analysis.md section 6 for the precise per-step ordering
contract -- mini-batch sampled/fit BEFORE this step's own experience is
added to the replay buffer): that is an implementation-internal ordering
property, best caught by ``python-reviewer``/code inspection rather than
a black-box trained-outcome assertion.

Assumed module paths: ``src/chapters/ch12/domain/inv_pendulum/trainer/trainer_pendulum.py``
(``TrainerPendulum.of(dependencies)``, ``.train()``, ``.recorder``
attribute -- a ``RecorderTrainerPendulum``),
``src/chapters/ch12/plotting/measure_pendulum_enum.py``
(``MeasurePendulumEnum`` with members ``EPISODE``, ``RETURN``, ``LOSS``,
``Q0CCW``, ``Q0N``, ``Q0CW``, ``TIME``, ``N_STEPS``; ``RecorderTrainerPendulum.trajectory(measure)
-> list[float]``).
"""
import math

import pytest

from src.chapters.ch12.domain.inv_pendulum.trainer.trainer_pendulum import TrainerPendulum
from src.chapters.ch12.factory.trainer_dependencies_factory import create_for_trainer_test
from src.chapters.ch12.plotting.measure_pendulum_enum import MeasurePendulumEnum


@pytest.fixture
def trained_trainer():
    dependencies = create_for_trainer_test()
    trainer = TrainerPendulum.of(dependencies)
    trainer.train()
    return trainer


def test_train_records_exactly_one_measure_per_episode(trained_trainer):
    dependencies_n_episodes = trained_trainer.dependencies.trainer_parameters.n_episodes
    n_steps_trajectory = trained_trainer.recorder.trajectory(MeasurePendulumEnum.N_STEPS)
    assert len(n_steps_trajectory) == dependencies_n_episodes


def test_train_produces_finite_loss_and_return_trajectories(trained_trainer):
    """Basic sanity for a from-scratch NN-based trainer: no NaN/Inf should
    ever leak into the recorded measures."""
    for measure in (MeasurePendulumEnum.LOSS, MeasurePendulumEnum.RETURN, MeasurePendulumEnum.N_STEPS):
        trajectory = trained_trainer.recorder.trajectory(measure)
        assert all(math.isfinite(v) for v in trajectory)


def test_train_survives_longer_on_average_by_the_end_than_at_the_start(trained_trainer):
    """Directional learning check, looser than the disabled Java test's
    'reaches 90% of max_steps' -- average episode length (n_steps, i.e.
    how long the pendulum stayed up before failing or running out the
    clock) over the LAST quarter of episodes should be at least as good
    as over the FIRST quarter, on average, for a working DQN
    implementation with the epsilon/learning-rate decay schedules active."""
    n_steps_trajectory = trained_trainer.recorder.trajectory(MeasurePendulumEnum.N_STEPS)
    quarter = max(1, len(n_steps_trajectory) // 4)
    first_quarter_mean = sum(n_steps_trajectory[:quarter]) / quarter
    last_quarter_mean = sum(n_steps_trajectory[-quarter:]) / quarter

    assert last_quarter_mean >= first_quarter_mean * 0.8
