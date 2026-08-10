"""Translated from TestMemoryWalk.java
(C:\\JavaCode\\relexp-java\\src\\test\\java\\chapters\\ch5\\TestMemoryWalk.java).

``MemoryWalk`` is a plain dict-backed ``StateMemoryMcI`` implementation:
starts empty, an unwritten read returns ``DEFAULT_VALUE`` (0.0), and
distinct states don't collide. Extra behavioral tests beyond the direct
Java translation (``is_present``/``size``) pin the rest of the
``StateMemoryMcI`` contract this agent's spec calls out under "memory
behavior", since Java's interface defines them even though
``TestMemoryWalk.java`` doesn't exercise them.
"""
import pytest

from src.chapters.ch5.implem.walk.memory_walk import DEFAULT_VALUE, MemoryWalk
from src.chapters.ch5.implem.walk.state_walk import StateWalk


def test_create_starts_empty():
    memory = MemoryWalk.create()
    assert memory.is_empty()
    assert memory.size() == 0


def test_read_unwritten_state_returns_default_value():
    memory = MemoryWalk.create()
    assert memory.read(StateWalk.of(0)) == pytest.approx(DEFAULT_VALUE)


def test_write_then_read_round_trips():
    memory = MemoryWalk.create()
    memory.write(StateWalk.of(0), 10.0)
    assert memory.read(StateWalk.of(0)) == pytest.approx(10.0)


def test_two_distinct_states_do_not_collide():
    memory = MemoryWalk.create()
    memory.write(StateWalk.of(0), 10.0)
    memory.write(StateWalk.of(1), 5.0)
    assert memory.read(StateWalk.of(0)) == pytest.approx(10.0)
    assert memory.read(StateWalk.of(1)) == pytest.approx(5.0)


def test_is_present_reflects_whether_a_state_was_written():
    memory = MemoryWalk.create()
    assert not memory.is_present(StateWalk.of(2))
    memory.write(StateWalk.of(2), 1.0)
    assert memory.is_present(StateWalk.of(2))


def test_size_counts_distinct_written_states_not_writes():
    memory = MemoryWalk.create()
    memory.write(StateWalk.of(2), 1.0)
    memory.write(StateWalk.of(2), 2.0)  # overwrite, not a new state
    memory.write(StateWalk.of(3), 3.0)
    assert memory.size() == 2
