"""Tests for chapters.ch12's neural contextual bandit
(``domain.bandit`` -- ``EnvironmentBanditWrapper``, ``BanditActionValueMemory``,
``BanditTrainerDependencies``, ``BanditActionValueTrainer``).

Java references: chapters.ch12.domain.bandit.environment.EnvironmentBanditWrapper,
chapters.ch12.domain.bandit.trainer.{BanditActionValueMemory,BanditTrainerDependencies,BanditActionValueTrainer}
(C:\\JavaCode\\relexp-java\\src\\main\\java\\chapters\\ch12\\domain\\bandit\\).
ZERO Java tests exist for any of these classes (ch12-analysis.md section
7) -- this file is entirely NEW coverage, per this chapter's translation
plan ("Test for the bandit trainer/memory ... add basic tests using the
assumed NN core interface").

Key behavior to preserve (ch12-analysis.md sections 2/6): the training
batch's target labels for EVERY row start from the network's OWN CURRENT
predictions (a fresh forward pass on the all-ones dummy input, repeated
for every row of the batch), and only the SAMPLED action's column gets
overwritten with the observed reward -- "only update the Q-value for the
action taken" (verbatim Java comment). The bandit's action-selection RNG
(``get_action_zero_or_one``) is DELIBERATELY SEEDED (``random.Random(0)``,
matching Java's ``new Random(0)``) -- a Python-vs-Java exact-sequence
match is NOT expected (different PRNG algorithms, ch12-analysis.md
section 10), but Python-vs-Python determinism for a fixed seed IS
expected and tested below. This seeded RNG is distinct from the bandit
ENVIRONMENT's own (unseeded) coin-flip randomness, inherited unchanged
from chapter 10's ``EnvironmentBandit``.

Assumed module paths:
``src/chapters/ch12/domain/bandit/environment/environment_bandit_wrapper.py``
(``EnvironmentBanditWrapper.of(env_parameters)``, ``.step(action_index: int) -> float``),
``src/chapters/ch12/domain/bandit/trainer/bandit_action_value_memory.py``
(``BanditActionValueMemory.create(learning_rate: float)``, ``.predict(inputs:
list[list[float]]) -> list[list[float]]``, ``.fit(inputs, targets)`` --
NOTE: no per-call `lr` argument, unlike ``AgentMemory.fit`` -- the bandit's
Adam updater is constructed once with a FIXED learning rate and never
re-set per Java source, so the wrapper stores its own learning rate and
passes it internally to the underlying ``DenseNetwork.fit(inputs, targets, lr)``
on every call; ``.n_inputs == 1``, ``.n_outputs == 2``),
``src/chapters/ch12/domain/bandit/trainer/bandit_trainer_parameters.py``
(``BanditTrainerParameters(n_epochs, learning_rate, batch_size,
n_epochs_between_logging)``),
``src/chapters/ch12/domain/bandit/trainer/bandit_trainer_dependencies.py``
(``BanditTrainerDependencies(memory, environment, trainer_parameters, rand:
random.Random)`` with ``.get_action_zero_or_one() -> int``,
``.get_value_of_action(action: int) -> float``),
``src/chapters/ch12/domain/bandit/trainer/bandit_action_value_trainer.py``
(``BanditActionValueTrainer.create(dependencies)``, ``.train()``,
``.recorder`` attribute with ``.size()``/iteration over per-epoch
measures).
"""
import random

import pytest

from src.chapters.ch10.factory.factory_environment_parameters_bandit import (
    very_high_left_probability,
)
from src.chapters.ch12.domain.bandit.environment.environment_bandit_wrapper import (
    EnvironmentBanditWrapper,
)
from src.chapters.ch12.domain.bandit.trainer.bandit_action_value_memory import BanditActionValueMemory
from src.chapters.ch12.domain.bandit.trainer.bandit_action_value_trainer import BanditActionValueTrainer
from src.chapters.ch12.domain.bandit.trainer.bandit_trainer_dependencies import BanditTrainerDependencies
from src.chapters.ch12.domain.bandit.trainer.bandit_trainer_parameters import BanditTrainerParameters

LEARNING_RATE = 0.01
DUMMY_INPUT = [[1.0]]


# ---------------------------------------------------------------------------
# BanditActionValueMemory -- tiny 1-input, 2-output linear network
# ---------------------------------------------------------------------------


def test_memory_predict_returns_two_q_values_for_the_dummy_input():
    memory = BanditActionValueMemory.create(LEARNING_RATE)
    output = memory.predict(DUMMY_INPUT)
    assert len(output) == 1
    assert len(output[0]) == 2


def test_memory_fit_only_moves_the_taken_actions_q_value():
    """Mirrors the 'only update the Q-value for the action taken' rule:
    fitting repeatedly with action 0's column set to a large reward and
    action 1's column left at the network's own prior prediction must
    push Q0 toward that reward while leaving Q1 close to its starting
    value."""
    memory = BanditActionValueMemory.create(learning_rate=0.05)
    q_before = memory.predict(DUMMY_INPUT)[0]

    for _ in range(300):
        targets = memory.predict(DUMMY_INPUT)  # start from own current predictions
        targets[0][0] = 5.0  # only overwrite action 0's column
        memory.fit(DUMMY_INPUT, targets)

    q_after = memory.predict(DUMMY_INPUT)[0]
    assert q_after[0] == pytest.approx(5.0, abs=1.0)
    assert q_after[1] == pytest.approx(q_before[1], abs=1.0)


# ---------------------------------------------------------------------------
# EnvironmentBanditWrapper -- thin adapter over chapter 10's EnvironmentBandit
# ---------------------------------------------------------------------------


def test_wrapper_step_returns_a_float_reward_for_either_action_index():
    wrapper = EnvironmentBanditWrapper.of(very_high_left_probability())
    for action_index in (0, 1):
        reward = wrapper.step(action_index)
        assert isinstance(reward, float)


def test_wrapper_left_action_pays_out_more_often_under_very_high_left_probability():
    wrapper = EnvironmentBanditWrapper.of(very_high_left_probability())
    n = 500
    left_rewards = [wrapper.step(0) for _ in range(n)]
    right_rewards = [wrapper.step(1) for _ in range(n)]
    assert sum(left_rewards) > sum(right_rewards)


# ---------------------------------------------------------------------------
# BanditTrainerDependencies -- seeded action-selection RNG
# ---------------------------------------------------------------------------


def test_get_action_zero_or_one_is_deterministic_for_a_fixed_seed():
    memory = BanditActionValueMemory.create(LEARNING_RATE)
    environment = EnvironmentBanditWrapper.of(very_high_left_probability())
    params = BanditTrainerParameters(n_epochs=1, learning_rate=LEARNING_RATE, batch_size=1,
                                      n_epochs_between_logging=1)

    dependencies_a = BanditTrainerDependencies(memory, environment, params, random.Random(0))
    dependencies_b = BanditTrainerDependencies(memory, environment, params, random.Random(0))

    sequence_a = [dependencies_a.get_action_zero_or_one() for _ in range(50)]
    sequence_b = [dependencies_b.get_action_zero_or_one() for _ in range(50)]
    assert sequence_a == sequence_b
    assert set(sequence_a) <= {0, 1}


# ---------------------------------------------------------------------------
# BanditActionValueTrainer -- the training loop
# ---------------------------------------------------------------------------


@pytest.fixture
def dependencies():
    memory = BanditActionValueMemory.create(learning_rate=0.05)
    environment = EnvironmentBanditWrapper.of(very_high_left_probability())
    params = BanditTrainerParameters(n_epochs=30, learning_rate=0.05, batch_size=4,
                                      n_epochs_between_logging=10)
    return BanditTrainerDependencies(memory, environment, params, random.Random(0))


def test_train_records_exactly_one_measure_per_epoch(dependencies):
    trainer = BanditActionValueTrainer.create(dependencies)
    trainer.train()
    assert trainer.recorder.size() == dependencies.trainer_parameters.n_epochs


def test_train_learns_to_prefer_the_higher_paying_left_action():
    memory = BanditActionValueMemory.create(learning_rate=0.1)
    environment = EnvironmentBanditWrapper.of(very_high_left_probability())
    params = BanditTrainerParameters(n_epochs=800, learning_rate=0.1, batch_size=8,
                                      n_epochs_between_logging=100)
    dependencies = BanditTrainerDependencies(memory, environment, params, random.Random(0))

    trainer = BanditActionValueTrainer.create(dependencies)
    trainer.train()

    q_left, q_right = memory.predict(DUMMY_INPUT)[0]
    assert q_left > q_right
