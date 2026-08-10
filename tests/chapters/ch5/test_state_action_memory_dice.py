"""Tests for ``implem.dice.state_action_memory_dice.StateActionMemoryDice``.

Java reference: chapters.ch5.implem.dice.StateActionMemoryDice
(C:\\JavaCode\\relexp-java\\src\\main\\java\\chapters\\ch5\\implem\\dice\\StateActionMemoryDice.java)

No Java test exists; added per this agent's spec ("memory behavior").

KEY QUIRK, distinct from ``MemoryWalk``/``StateMemorySplitting`` (whose
default unwritten value is a plain 0.0): an unwritten read here returns
``sampler.generateSample()`` from a
``NormalSampler(mean=4.0, std=0.0)`` -- since std=0.0,
``random.gauss(4.0, 0.0)`` is DETERMINISTIC and always returns exactly
4.0, so this is a deterministic OPTIMISTIC-initialization default of
4.0, dressed up as a (currently degenerate) stochastic sampler.
ch5-analysis.md section 2 explicitly warns: preserve the
``NormalSampler``-based default literally (do not silently simplify to a
plain constant 4.0), since the mean/std are configurable constants a
later chapter or variant could change to something genuinely stochastic.
"""
import pytest

from src.chapters.ch5.implem.dice.action_dice import ActionDice
from src.chapters.ch5.implem.dice.state_action_memory_dice import (
    DEFAULT_VALUE_MEAN,
    DEFAULT_VALUE_STD,
    StateActionMemoryDice,
)
from src.chapters.ch5.implem.dice.state_dice import StateDice


def test_default_value_mean_and_std_match_the_java_constants():
    assert DEFAULT_VALUE_MEAN == pytest.approx(4.0)
    assert DEFAULT_VALUE_STD == pytest.approx(0.0)


def test_create_starts_empty():
    memory = StateActionMemoryDice.create()
    assert memory.is_empty()
    assert memory.size() == 0


def test_read_unwritten_state_action_returns_exactly_4_since_std_is_zero():
    memory = StateActionMemoryDice.create()
    state = StateDice.of(3, 0)
    for _ in range(20):
        assert memory.read(state, ActionDice.T) == pytest.approx(4.0)


def test_write_then_read_round_trips():
    memory = StateActionMemoryDice.create()
    state = StateDice.of(3, 0)
    memory.write(state, ActionDice.T, 7.5)
    assert memory.read(state, ActionDice.T) == pytest.approx(7.5)


def test_different_actions_for_the_same_state_do_not_collide():
    memory = StateActionMemoryDice.create()
    state = StateDice.of(3, 0)
    memory.write(state, ActionDice.T, 10.0)
    memory.write(state, ActionDice.S, 1.0)
    assert memory.read(state, ActionDice.T) == pytest.approx(10.0)
    assert memory.read(state, ActionDice.S) == pytest.approx(1.0)


def test_writing_one_action_does_not_affect_the_other_actions_default():
    memory = StateActionMemoryDice.create()
    state = StateDice.of(3, 0)
    memory.write(state, ActionDice.T, 10.0)
    assert memory.read(state, ActionDice.S) == pytest.approx(4.0)  # still default


def test_size_counts_distinct_written_state_action_pairs():
    memory = StateActionMemoryDice.create()
    state = StateDice.of(3, 0)
    memory.write(state, ActionDice.T, 1.0)
    memory.write(state, ActionDice.T, 2.0)  # overwrite, not new
    memory.write(state, ActionDice.S, 3.0)
    assert memory.size() == 2
