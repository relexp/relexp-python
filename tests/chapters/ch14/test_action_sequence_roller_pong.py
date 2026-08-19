"""Tests for chapters.ch14's ``ActionSequenceRoller`` -- rolls a fixed
action sequence through the environment and accumulates a discounted
return, optionally bootstrapped by the long memory's value estimate of
the final (non-terminal) state.

Java reference: chapters.ch14.domain.planner.ActionSequenceRoller
(C:\\JavaCode\\relexp-java\\src\\main\\java\\chapters\\ch14\\domain\\planner\\ActionSequenceRoller.java),
translated from
C:\\JavaCode\\relexp-java\\src\\test\\java\\chapters\\ch14\\TestActionSequenceRollerPong.java.

Behavior to preserve (ch14-analysis.md sections 2/6):

* ``roll(state, actions, memory)`` steps the environment through
  ``actions``, breaking early on the FIRST terminal step, collecting
  each step's reward.
* If the rollout does NOT end terminal, the long memory's value estimate
  of the interpreted FINAL state is APPENDED as one more entry in the
  rewards list before computing the discounted sum -- i.e. bootstrapping
  extends a truncated (non-terminal) rollout with an estimated
  continuation value.
* ``acc_rewards = discounted_sum(rewards, gamma)`` over that (possibly
  memory-augmented) list.

Deliberately NOT pinned down here (per ch14-analysis.md sections 2/6/10):
the ``n_steps`` off-by-one. In the Java source, ``nSteps(rewards.size())``
is read AFTER the conditional bootstrap-value append, so ``n_steps`` is
inflated by exactly 1 whenever a rollout ends non-terminal (the bootstrap
value counts as a "step"). The one Java assertion that touches
``n_steps`` (``n_steps() < n_actions`` in the MANY-still-actions case
below) holds regardless of which interpretation is chosen, since that
rollout ends TERMINAL (no bootstrap append happens in that case) --  so
this port, like the Java original, does not actually distinguish the two
possible ``n_steps`` semantics. Whether ``n_steps`` should count the
bootstrap entry is a decision for chapter-converter/python-reviewer (see
``claude/translation/ch14-test-notes.md``).

Assumed module paths: ``src/chapters/ch14/domain/planner/action_sequence_roller.py``
(``ActionSequenceRoller.of(environment, interpreter, trainer_settings)``,
``.roll(state, actions, memory) -> RollingResult``),
``src/chapters/ch14/domain/planner/rolling_result.py``
(``RollingResult(acc_rewards, is_end_terminal, is_end_fail, n_steps)``),
``src/chapters/ch14/implem/pong_memory/long_memory_zero.py``
(``LongMemoryZero.create()`` -- always reads 0.0),
``src/chapters/ch14/implem/pong_memory/ball_hit_floor_calculator.py``,
``src/chapters/ch14/implem/pong_memory/state_interpreter_pong.py``,
``src/chapters/ch14/factory/factory_pong_settings.py``,
``src/chapters/ch14/factory/factory_trainer_settings.py``
(``for_running()``).
"""
import math

import pytest

from src.chapters.ch14.domain.planner.action_sequence_roller import ActionSequenceRoller
from src.chapters.ch14.factory.factory_pong_settings import create as create_pong_settings
from src.chapters.ch14.factory.factory_trainer_settings import for_running as trainer_settings_for_running
from src.chapters.ch14.implem.pong.action_pong import ActionPong
from src.chapters.ch14.implem.pong.environment_pong import EnvironmentPong
from src.chapters.ch14.implem.pong.pos_xy import PosXy
from src.chapters.ch14.implem.pong.state_pong import StatePong
from src.chapters.ch14.implem.pong_memory.ball_hit_floor_calculator import BallHitFloorCalculator
from src.chapters.ch14.implem.pong_memory.long_memory_zero import LongMemoryZero
from src.chapters.ch14.implem.pong_memory.state_interpreter_pong import StateInterpreterPong

HEAD_SOUTH = -math.pi / 2
STILL_FOR_A_WHILE = 0.5
TOL = 0.001


@pytest.fixture
def env_settings():
    return create_pong_settings()


@pytest.fixture
def roller(env_settings):
    environment = EnvironmentPong.of(env_settings)
    calculator = BallHitFloorCalculator.of(environment, env_settings)
    interpreter = StateInterpreterPong.create(calculator)
    trainer_settings = trainer_settings_for_running()
    return ActionSequenceRoller.of(environment, interpreter, trainer_settings)


@pytest.fixture
def start_state(env_settings):
    return StatePong.of(
        PosXy.of(env_settings.x_mid(), env_settings.y_mid()),
        env_settings.x_max(),  # paddle far right
        HEAD_SOUTH,
        STILL_FOR_A_WHILE)


@pytest.fixture
def memory():
    return LongMemoryZero.create()


def test_few_still_actions_not_terminal_zero_acc_reward(roller, start_state, memory):
    actions = [ActionPong.STILL, ActionPong.STILL]
    result = roller.roll(start_state, actions, memory)

    assert result.is_end_fail is False
    assert result.is_end_terminal is False
    assert result.acc_rewards == pytest.approx(0.0, abs=TOL)


def test_many_still_actions_eventually_terminal_nonzero_acc_reward(roller, start_state, memory):
    n_actions = 100
    actions = [ActionPong.STILL] * n_actions
    result = roller.roll(start_state, actions, memory)

    assert result.is_end_fail is True
    assert result.is_end_terminal is True
    assert result.acc_rewards != pytest.approx(0.0, abs=TOL)
    assert result.n_steps < n_actions
