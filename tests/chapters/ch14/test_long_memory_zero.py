"""NEW small tests for chapters.ch14's ``LongMemoryZero`` -- an
always-zero, read-only placeholder "long memory" used by planner tests
(``TestPlannerWithAlwaysZeroMemory``/``TestPlannerZeroShallowPlanner``,
``TestActionSequenceRollerPong``) wherever no trained value signal should
be assumed.

Java reference: chapters.ch14.implem.pong_memory.LongMemoryZero
(C:\\JavaCode\\relexp-java\\src\\main\\java\\chapters\\ch14\\implem\\pong_memory\\LongMemoryZero.java).
No standalone Java test file exists for this tiny class -- its
``read() == 0`` behavior is exercised only indirectly through the
planner/roller tests that consume it. Added here per this agent's spec
("add small tests when important behavior is insufficiently covered"),
since its OTHER defining behavior -- both ``fit`` overloads and ``write``
unconditionally raising, since this memory is read-only-zero and cannot
be trained -- is not exercised anywhere else in the ported suite.

Assumed module path: ``src/chapters/ch14/implem/pong_memory/long_memory_zero.py``
(``LongMemoryZero.create() -> LongMemoryZero``, ``.read(state) -> float``
(always ``0.0``), ``.fit(data)`` / ``.fit(data, n_fits)`` (both raise
``NotImplementedError``), ``.write(state, value)`` (raises
``NotImplementedError``)).
"""
import pytest

from src.chapters.ch14.implem.pong.state_long_pong import StateLongPong
from src.chapters.ch14.implem.pong_memory.long_memory_zero import LongMemoryZero
from src.core.gadget.training.train_data import TrainData


@pytest.fixture
def memory():
    return LongMemoryZero.create()


def test_read_is_always_zero_regardless_of_state(memory):
    assert memory.read(StateLongPong.of(0.0, 0.0)) == 0.0
    assert memory.read(StateLongPong.of(1.5, 3.2)) == 0.0
    assert memory.read(StateLongPong.of(-1.0, 100.0)) == 0.0


def test_fit_one_arg_raises_because_memory_is_read_only(memory):
    with pytest.raises(NotImplementedError):
        memory.fit(TrainData.empty())


def test_fit_two_arg_raises_because_memory_is_read_only(memory):
    with pytest.raises(NotImplementedError):
        memory.fit(TrainData.empty(), 10)


def test_write_raises_because_memory_is_read_only(memory):
    with pytest.raises(NotImplementedError):
        memory.write(StateLongPong.of(0.0, 0.0), 5.0)
