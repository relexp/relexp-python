"""Tests for
``implem.splitting.start_state_supplier_most_left_splitting.StartStateSupplierMostLeftSplitting``
and ``implem.splitting.state_memory_splitting.StateMemorySplitting``.

Java references: chapters.ch5.implem.splitting.StartStateSupplierMostLeftSplitting,
StateMemorySplitting
(C:\\JavaCode\\relexp-java\\src\\main\\java\\chapters\\ch5\\implem\\splitting\\StartStateSupplierMostLeftSplitting.java,
 StateMemorySplitting.java)

No Java test exists; added per this agent's spec ("episode reset",
"memory behavior"). ``StartStateSupplierMostLeftSplitting`` always
returns the fixed state (0,1) -- the supplier actually wired into
``SplittingDependenciesFactory.optimalPolicy``/``createSplittingRandomPolicy``
(though ``RunnerPlotErrorVersusIterationForSplittingPath`` overrides it
with the random supplier for its specific comparison -- see
ch5-analysis.md section 3/6). ``StateMemorySplitting`` is a plain
dict-backed state-value memory identical in shape to ``MemoryWalk``.
"""
from src.chapters.ch5.implem.splitting.start_state_supplier_most_left_splitting import (
    StartStateSupplierMostLeftSplitting,
)
from src.chapters.ch5.implem.splitting.state_memory_splitting import (
    StateMemorySplitting,
)
from src.chapters.ch5.implem.splitting.state_splitting_mc import StateSplittingMc


def test_start_state_is_always_0_1():
    supplier = StartStateSupplierMostLeftSplitting.create()
    for _ in range(10):
        assert supplier.get_start_state() == StateSplittingMc.of(0, 1)


def test_memory_starts_empty():
    memory = StateMemorySplitting.create()
    assert memory.is_empty()


def test_memory_read_unwritten_state_returns_zero_default():
    memory = StateMemorySplitting.create()
    assert memory.read(StateSplittingMc.of(1, 1)) == 0.0


def test_memory_write_then_read_round_trips():
    memory = StateMemorySplitting.create()
    memory.write(StateSplittingMc.of(1, 1), 0.75)
    assert memory.read(StateSplittingMc.of(1, 1)) == 0.75


def test_memory_two_distinct_states_do_not_collide():
    memory = StateMemorySplitting.create()
    memory.write(StateSplittingMc.of(0, 1), 1.0)
    memory.write(StateSplittingMc.of(2, 1), 2.0)
    assert memory.read(StateSplittingMc.of(0, 1)) == 1.0
    assert memory.read(StateSplittingMc.of(2, 1)) == 2.0
