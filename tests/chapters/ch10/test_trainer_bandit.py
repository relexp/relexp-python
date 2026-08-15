"""Tests for chapters.ch10.bandit.domain.trainer.TrainerBandit.

Java reference: chapters.ch10.bandit.domain.trainer.TrainerBandit
(C:\\JavaCode\\relexp-java\\src\\main\\java\\chapters\\ch10\\bandit\\domain\\trainer\\TrainerBandit.java),
translated from
C:\\JavaCode\\relexp-java\\src\\test\\java\\chapters\\ch10\\TestTrainerBandit.java.

The episode loop (ch10-analysis.md section 6): for each of nEpisodes
episodes, generate the (single-experience) episode, compute
returnAtT = reward (t==0 assertion -- only single-step episodes are
supported), compute action probabilities and gradLog USING THE MEMORY AS
IT STOOD BEFORE THIS UPDATE, update memory, then record measures.

This is the chapter's only end-to-end bandit regression test
(ch10-analysis.md section 7) -- ported with the same tolerances/episode
count (100 episodes, equalProbability agent vs. veryHighLeftProbability
(0.9) environment, forTest() params lr=0.1) since it is the closest thing
to proof the discrete policy-gradient update actually learns.

Assumed module paths:
``src/chapters/ch10/bandit/domain/trainer/trainer_bandit.py`` -- class
``TrainerBandit`` with ``.of(dependencies)``, ``.train()``, and public
``.dependencies``/``.recorder`` attributes (no getters, per CLAUDE.md).
``src/chapters/ch10/bandit/domain/trainer/trainer_dependencies_bandit.py``
-- ``TrainerDependenciesBandit`` bundling ``agent``/``environment``/
``trainer_parameters``, with ``.of(agent, environment, trainer_parameters)``.
"""
import pytest

from src.chapters.ch10.bandit.domain.agent.agent_bandit import AgentBandit
from src.chapters.ch10.bandit.domain.environment.action_bandit import ActionBandit
from src.chapters.ch10.bandit.domain.environment.environment_bandit import EnvironmentBandit
from src.chapters.ch10.bandit.domain.environment.step_return_bandit import StepReturnBandit
from src.chapters.ch10.bandit.domain.trainer.trainer_bandit import TrainerBandit
from src.chapters.ch10.bandit.domain.trainer.trainer_dependencies_bandit import (
    TrainerDependenciesBandit,
)
from src.chapters.ch10.factory.factory_agent_parameters_bandit import equal_probability
from src.chapters.ch10.factory.factory_environment_parameters_bandit import (
    very_high_left_probability,
)
from src.chapters.ch10.factory.factory_trainer_parameters_bandit import for_test
from src.chapters.ch10.plotting.measures_bandit_enum import MeasuresBanditEnum

HIGH_PROB = 0.7
LOW_PROB = 1 - HIGH_PROB


@pytest.fixture
def trainer():
    agent = AgentBandit.of(equal_probability())
    environment_left_better = EnvironmentBandit.of(very_high_left_probability())
    trainer_par = for_test()
    dependencies = TrainerDependenciesBandit.of(agent, environment_left_better, trainer_par)
    return TrainerBandit.of(dependencies)


def test_when_trained_then_probabilities_ok(trainer):
    trainer.train()
    recorder = trainer.recorder
    agent = trainer.dependencies.agent
    traj_g = recorder.trajectory(MeasuresBanditEnum.SUMREWARDS)
    probs = agent.action_probabilities()
    avg_g = sum(traj_g) / len(traj_g)

    assert probs[0] > HIGH_PROB
    assert probs[1] < LOW_PROB
    assert avg_g > 0.5


def test_recorder_has_exactly_one_measure_per_episode(trainer):
    trainer.train()
    assert trainer.recorder.size() == 100  # for_test()'s n_episodes


def test_train_clears_any_previous_recording_before_training_again(trainer):
    """Java's TrainerBandit.train() calls recorder.clear() at the start
    of every train() call -- retraining must not accumulate measures
    across calls."""
    trainer.train()
    trainer.train()
    assert trainer.recorder.size() == 100


def test_probs_and_grad_log_are_recorded_from_pre_update_memory():
    """RL correctness (ch10-analysis.md section 6): probs/gradLog used
    for BOTH the update and the recorded measures must reflect the
    memory as it stood BEFORE that episode's update, not after. This is
    tested deterministically by monkeypatching the stochastic
    action-choice/environment-reward calls (no seeding exists in Java,
    but this ordering property is implementation-independent and needs a
    controlled reward to be reliably distinguishable from a no-op)."""
    agent = AgentBandit.of(equal_probability())  # z=[1,1] -> probs exactly [0.5, 0.5]
    environment = EnvironmentBandit.of(very_high_left_probability())
    trainer_par = for_test()  # lr=0.1
    dependencies = TrainerDependenciesBandit.of(agent, environment, trainer_par)
    trainer = TrainerBandit.of(dependencies)

    # Force a deterministic, always-rewarded LEFT action every episode.
    dependencies.agent.choose_action = lambda: ActionBandit.LEFT
    dependencies.environment.step = lambda action: StepReturnBandit(reward=1.0, is_coin=True)

    trainer.train()
    prob_left_traj = trainer.recorder.trajectory(MeasuresBanditEnum.PROBLEFT)
    grad_log_left_traj = trainer.recorder.trajectory(MeasuresBanditEnum.GRADLOGLEFT)

    # Episode 0 must record the UNTOUCHED initial policy (exactly 0.5),
    # not a value already nudged by that same episode's update.
    assert prob_left_traj[0] == pytest.approx(0.5)
    assert grad_log_left_traj[0] == pytest.approx(1 - 0.5)  # onehot(LEFT) - [0.5,0.5] -> 0.5

    # Reconstruct the expected trajectory by hand-driving the exact
    # documented update rule and compare element-wise.
    import math

    lr = trainer_par.learning_rate
    z0, z1 = 1.0, 1.0
    expected_probs = []
    for _ in range(trainer_par.n_episodes):
        e0, e1 = math.exp(z0), math.exp(z1)
        p0 = e0 / (e0 + e1)
        expected_probs.append(p0)
        grad0 = 1 - p0
        grad1 = 0 - (1 - p0)
        z0 += lr * 1.0 * grad0
        z1 += lr * 1.0 * grad1

    assert prob_left_traj == pytest.approx(expected_probs, abs=1e-9)
