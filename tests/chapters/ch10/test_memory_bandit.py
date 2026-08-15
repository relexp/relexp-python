"""Tests for chapters.ch10.bandit.domain.agent.MemoryBandit.

Java reference: chapters.ch10.bandit.domain.agent.MemoryBandit
(C:\\JavaCode\\relexp-java\\src\\main\\java\\chapters\\ch10\\bandit\\domain\\agent\\MemoryBandit.java),
translated from
C:\\JavaCode\\relexp-java\\src\\test\\java\\chapters\\ch10\\TestMemoryBandit.java.

Wraps a mutable ``z_array`` (softmax-policy memory parameters, size 2 for
the two-armed bandit); ``add(dz)`` does an element-wise in-place add,
length-checked.

Assumed module paths:
``src/chapters/ch10/bandit/domain/agent/memory_bandit.py`` -- class
``MemoryBandit`` with ``.of(parameters)``, ``.get_memory_parameters()``,
``.add(dz)`` (raises ``ValueError`` on length mismatch, per this
codebase's ``Preconditions -> ValueError`` convention).
``src/chapters/ch10/bandit/domain/agent/agent_parameters_bandit.py`` --
dataclass ``AgentParametersBandit(z_array_init: list[float])``.
"""
import pytest

from src.chapters.ch10.bandit.domain.agent.agent_parameters_bandit import AgentParametersBandit
from src.chapters.ch10.bandit.domain.agent.memory_bandit import MemoryBandit


@pytest.fixture
def memory_bandit():
    parameters = AgentParametersBandit(z_array_init=[1.0, 2.0])
    return MemoryBandit.of(parameters)


def test_constructor(memory_bandit):
    assert memory_bandit is not None
    assert memory_bandit.get_memory_parameters() == pytest.approx([1.0, 2.0])


def test_add(memory_bandit):
    dz = [0.1, 0.2]
    memory_bandit.add(dz)
    assert memory_bandit.get_memory_parameters() == pytest.approx([1.1, 2.2])


def test_add_invalid_length_raises(memory_bandit):
    dz = [0.1, 0.2, 3.0]
    with pytest.raises(ValueError):
        memory_bandit.add(dz)


def test_get_memory_parameters(memory_bandit):
    assert memory_bandit.get_memory_parameters() == pytest.approx([1.0, 2.0])


def test_add_is_cumulative_across_calls(memory_bandit):
    """Additional: add() must accumulate, not overwrite -- the whole
    policy-gradient update relies on repeated in-place accumulation."""
    memory_bandit.add([0.1, 0.1])
    memory_bandit.add([0.1, 0.1])
    assert memory_bandit.get_memory_parameters() == pytest.approx([1.2, 2.2])
