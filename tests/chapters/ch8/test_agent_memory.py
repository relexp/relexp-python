"""Tests for the new ``chapters.ch8.domain.agent.AgentMemory`` (and the
test-fixture ``chapters.ch8.factory.agent_memory_factory``).

Java references:
* chapters.ch8.domain.agent.memory.AgentMemory
  (C:\\JavaCode\\relexp-java\\src\\main\\java\\chapters\\ch8\\domain\\agent\\memory\\AgentMemory.java)
* chapters.ch8.factory.AgentMemoryFactory
  (C:\\JavaCode\\relexp-java\\src\\main\\java\\chapters\\ch8\\factory\\AgentMemoryFactory.java)
translated from TestAgentMemory.java
(C:\\JavaCode\\relexp-java\\src\\test\\java\\chapters\\ch8\\TestAgentMemory.java).

**The single most important test in this file is
``test_no_duplicate_state_action_objects_in_memory``** (explicitly
commented "Tricky one" / "A very important test" in the Java source):
writing to ``(s1, a)`` and then to ``(s2, a)``, where ``s2`` has the same
``(n_occupied, fee)`` as ``s1`` but a DIFFERENT ``n_steps``, must leave
exactly ONE entry in memory (the second write overwrites the first's
slot). This is the direct end-to-end proof that ``StateParking``'s
step-count-excluding equality/hash (test_state_parking.py) actually keeps
``AgentMemory``'s dict bounded across a long training run, rather than
leaking a new entry every single step.

DEVIATION from a literal translation: Java's ``AgentMemory.read`` is
overloaded (``read(StateActionParking)`` and ``read(StateParking,
ActionParking)``). Python has no method overloading, so this port
collapses it to a single ``read(StateActionParking)`` -- call sites that
would have used the two-argument Java overload construct the key
explicitly via ``StateActionParking.of(state, action)`` instead. Noted in
ch8-test-notes.md.
"""
import pytest

from src.chapters.ch8.domain.agent.agent_memory import AgentMemory
from src.chapters.ch8.domain.agent.state_action_parking import StateActionParking
from src.chapters.ch8.domain.environment import start_state_supplier
from src.chapters.ch8.domain.environment.action_parking import ActionParking
from src.chapters.ch8.domain.environment.fee_enum import FeeEnum
from src.chapters.ch8.domain.environment.state_parking import StateParking
from src.chapters.ch8.factory import agent_memory_factory, agent_parking_parameters_factory, parking_parameters_factory

TOL = 1e-6


@pytest.fixture
def agent_parameters():
    return agent_parking_parameters_factory.for_test()


@pytest.fixture
def agent_memory(agent_parameters):
    return AgentMemory.of(agent_parameters)


def test_read_action_values_returns_all_actions(agent_memory):
    state = StateParking.of_start(0, FeeEnum.NotCharging)
    action_values = agent_memory.read_action_values(state)
    assert len(action_values) == len(ActionParking.all_actions())
    assert set(action_values.keys()) == set(ActionParking.all_actions())


def test_value_on_empty_memory_equals_default_value(agent_memory, agent_parameters):
    state = StateParking.of_start(0, FeeEnum.NotCharging)
    assert agent_memory.value(state) == pytest.approx(agent_parameters.default_value_state_action, abs=TOL)


def test_fit_changes_the_stored_value_and_returns_a_nonzero_error(agent_memory):
    state = StateParking.of_start(0, FeeEnum.NotCharging)
    action = ActionParking.all_actions()[0]
    sa = StateActionParking.of(state, action)
    err = agent_memory.fit(sa, value_tar=10.0, learning_rate=0.1)
    assert err != pytest.approx(0.0)
    assert agent_memory.read(sa) != pytest.approx(0.0)


def test_write_and_read_round_trip(agent_memory):
    state = StateParking.of_start(0, FeeEnum.NotCharging)
    action = ActionParking.all_actions()[0]
    sa = StateActionParking.of(state, action)
    agent_memory.write(sa, 10.0)
    assert agent_memory.read(sa) == pytest.approx(10.0, abs=TOL)


def test_read_unknown_state_action_returns_default(agent_memory):
    state = StateParking.of_start(0, FeeEnum.NotCharging)
    action = ActionParking.all_actions()[0]
    sa = StateActionParking.of(state, action)
    assert agent_memory.read(sa) == pytest.approx(0.0, abs=TOL)


# ---------------------------------------------------------------------------
# AgentMemoryFactory-backed hashing tests
# ---------------------------------------------------------------------------


def test_correct_hashing_then_correct_nof_items_memory(agent_memory):
    from src.core.gadget.cond.counter import Counter

    parameters = parking_parameters_factory.for_test()
    counter = Counter.empty()
    agent_memory_factory.fill_memory(parameters, counter, agent_memory)
    assert counter.count == agent_memory.get_number_of_fitted_state_actions()


def test_correct_hashing_then_correct_value(agent_memory):
    parameters = parking_parameters_factory.for_test()
    from src.core.gadget.cond.counter import Counter

    agent_memory_factory.fill_memory(parameters, Counter.empty(), agent_memory)
    for _ in range(100):
        state = start_state_supplier.random_occup_random_fee(parameters)()
        for a in ActionParking.all_actions():
            sa = StateActionParking.of(state, a)
            assert agent_memory.read(sa) == pytest.approx(
                agent_memory_factory.get_mocked_value(state, a, parameters), abs=TOL)


def test_no_duplicate_state_action_objects_in_memory(agent_memory):
    """Tricky one (per the Java source's own comment). s2 has different
    n_steps than s1 but must land in the same memory slot."""
    parameters = parking_parameters_factory.for_test()
    s1 = start_state_supplier.random_occup_random_fee(parameters)()
    s2 = StateParking.of(s1.n_occupied, s1.fee, s1.n_steps + 1)  # different n_steps only
    a = ActionParking.random()

    sa1 = StateActionParking.of(s1, a)
    sa2 = StateActionParking.of(s2, a)
    agent_memory.write(sa1, 0.37)
    agent_memory.write(sa2, 0.37)

    assert agent_memory.get_number_of_fitted_state_actions() == 1


def test_no_duplicate_state_action_objects_in_memory_second_write_wins(agent_memory):
    """Strengthens the Java original: not only must the count stay at 1,
    the SECOND write's value must be the one that survives (an ordinary
    dict-overwrite semantic) -- this would catch a translation that
    accidentally used ``setdefault``-like insert-only semantics."""
    parameters = parking_parameters_factory.for_test()
    s1 = start_state_supplier.random_occup_random_fee(parameters)()
    s2 = StateParking.of(s1.n_occupied, s1.fee, s1.n_steps + 5)
    a = ActionParking.random()

    agent_memory.write(StateActionParking.of(s1, a), 1.0)
    agent_memory.write(StateActionParking.of(s2, a), 2.0)

    assert agent_memory.get_number_of_fitted_state_actions() == 1
    assert agent_memory.read(StateActionParking.of(s1, a)) == pytest.approx(2.0, abs=TOL)


# ---------------------------------------------------------------------------
# fit() clipping behavior (ch8-analysis.md section 6 point 3)
# ---------------------------------------------------------------------------


def test_fit_clips_the_applied_update_but_returns_the_unclipped_error(agent_parameters):
    """AgentMemory.fit must clip the delta actually WRITTEN to
    +/- td_max, but still RETURN the unclipped err0 -- the trainer relies
    on this unclipped value to update the running average-reward
    estimate (ch8-analysis.md section 6 point 3)."""
    import dataclasses

    small_td_max_params = dataclasses.replace(agent_parameters, td_max=1.0, default_value_state_action=0.0)
    memory = AgentMemory.of(small_td_max_params)
    state = StateParking.of_start(0, FeeEnum.NotCharging)
    sa = StateActionParking.of(state, ActionParking.ACCEPT)

    value_tar = 1000.0  # far beyond td_max=1.0 -> clipping must kick in
    learning_rate = 1.0
    err = memory.fit(sa, value_tar, learning_rate)

    assert err == pytest.approx(1000.0, abs=TOL)  # unclipped: value_tar - 0.0
    assert memory.read(sa) == pytest.approx(1.0, abs=TOL)  # write clipped to +td_max
