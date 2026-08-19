"""Tests for chapters.ch14's ``ReplayBuffer``.

Java reference: chapters.ch14.domain.trainer.ReplayBuffer
(C:\\JavaCode\\relexp-java\\src\\main\\java\\chapters\\ch14\\domain\\trainer\\ReplayBuffer.java),
translated from
C:\\JavaCode\\relexp-java\\src\\test\\java\\chapters\\ch14\\TestReplayBuffer.java.

Behavior to preserve (ch14-analysis.md sections 2/6) -- this chapter's
``ReplayBuffer`` differs from BOTH the already-ported
``TrainData.create_batch`` (unique indices, no replacement) AND
chapter 12's ``ReplayBuffer`` (``is_full() = size() > max``, strictly
greater-than):

* ``sample_mini_batch()`` samples ``min(size(), size_mini_batch)`` items
  WITH REPLACEMENT -- each draw is an INDEPENDENT random index, so the
  same buffer element can appear more than once in a single mini-batch.
  Do NOT reuse ``TrainData.create_batch`` here.
* ``is_full()`` is ``size() >= max_size_replay_buffer`` -- GREATER-THAN-
  OR-EQUAL (confirmed directly against the Java source; this is the
  OPPOSITE convention from chapter 12's ReplayBuffer, which uses a
  strict ``>``). ``maybe_delete_old_experience()`` therefore evicts
  starting at EXACTLY ``max_size_replay_buffer``, one step earlier than
  chapter 12's buffer would.
* ``maybe_delete_old_experience()`` removes exactly ONE uniformly-random
  element (despite the "old" in the name, eviction is NOT FIFO).

Assumed module paths: ``src/chapters/ch14/domain/trainer/replay_buffer.py``
(``ReplayBuffer.of(trainer_settings) -> ReplayBuffer``, ``.add(experience)``,
``.size() -> int``, ``.sample_mini_batch() -> list[Experience]``,
``.maybe_delete_old_experience()``, ``.is_full() -> bool``, ``.buffer``
list attribute), ``src/chapters/ch14/domain/environment/experience.py``
(``Experience.of(state, action, step_return)``), ``src/chapters/ch14/domain/environment/step_return.py``
(``StepReturn.empty()``), ``src/chapters/ch14/implem/pong/state_pong.py``
(``StatePong.empty()``), ``src/chapters/ch14/factory/factory_dependencies.py``
(``for_test(trainer_settings)``).
"""
import pytest

from src.chapters.ch14.domain.environment.experience import Experience
from src.chapters.ch14.domain.environment.step_return import StepReturn
from src.chapters.ch14.domain.trainer.replay_buffer import ReplayBuffer
from src.chapters.ch14.factory.factory_dependencies import for_test as dependencies_for_test
from src.chapters.ch14.factory.factory_trainer_settings import for_test as trainer_settings_for_test
from src.chapters.ch14.implem.pong.action_pong import ActionPong
from src.chapters.ch14.implem.pong.state_pong import StatePong

EXP = Experience.of(StatePong.empty(), ActionPong.STILL, StepReturn.empty())


@pytest.fixture
def dependencies():
    return dependencies_for_test(trainer_settings_for_test())


@pytest.fixture
def replay_buffer(dependencies):
    return ReplayBuffer.of(dependencies.trainer_settings)


def test_size_starts_at_zero_and_grows_with_add(replay_buffer):
    assert replay_buffer.size() == 0
    replay_buffer.add(EXP)
    assert replay_buffer.size() == 1


def test_sample_mini_batch_size_matches_size_mini_batch_once_full_enough(replay_buffer, dependencies):
    for _ in range(20):
        replay_buffer.add(EXP)
    mini_batch = replay_buffer.sample_mini_batch()
    assert len(mini_batch) == dependencies.trainer_settings.size_mini_batch
    assert EXP in replay_buffer.buffer
    assert mini_batch[0] == EXP
    assert mini_batch[3] == EXP


def test_add_appends_to_the_underlying_buffer(replay_buffer):
    replay_buffer.add(EXP)
    assert EXP in replay_buffer.buffer


def test_sample_mini_batch_never_exceeds_buffer_size_when_buffer_is_smaller_than_mini_batch(
        replay_buffer, dependencies):
    replay_buffer.add(EXP)
    mini_batch = replay_buffer.sample_mini_batch()
    assert len(mini_batch) == min(replay_buffer.size(), dependencies.trainer_settings.size_mini_batch)


def test_is_full_boundary_is_reached_at_exactly_max_size_not_beyond(replay_buffer, dependencies):
    """Pins the GREATER-THAN-OR-EQUAL convention confirmed directly
    against the Java source (ch14-analysis.md section 2) -- the OPPOSITE
    of chapter 12's ReplayBuffer, which is strictly greater-than."""
    max_size = dependencies.trainer_settings.max_size_replay_buffer
    for _ in range(max_size):
        replay_buffer.add(EXP)
    assert replay_buffer.size() == max_size
    assert replay_buffer.is_full() is True


def test_maybe_delete_old_experience_brings_size_back_down_to_exactly_the_max(replay_buffer, dependencies):
    max_size = dependencies.trainer_settings.max_size_replay_buffer
    for _ in range(max_size + 1):
        replay_buffer.add(EXP)
    assert replay_buffer.size() == max_size + 1

    replay_buffer.maybe_delete_old_experience()
    assert replay_buffer.size() == max_size


def test_maybe_delete_old_experience_is_a_no_op_below_capacity(replay_buffer, dependencies):
    max_size = dependencies.trainer_settings.max_size_replay_buffer
    for _ in range(max_size - 1):
        replay_buffer.add(EXP)
    assert replay_buffer.is_full() is False

    replay_buffer.maybe_delete_old_experience()
    assert replay_buffer.size() == max_size - 1


def test_sample_mini_batch_samples_with_replacement_duplicates_are_possible(dependencies):
    """NEW: distinguishes with- vs. without-replacement sampling, which
    Java's own TestReplayBuffer does NOT (it only checks that specific
    elements are contained, using a buffer of identical experiences --
    ch14-analysis.md section 7). Adds `size_mini_batch` DISTINCT
    experiences (one per buffer slot) so `min_size == buffer size`:
    WITHOUT replacement this would always be a full permutation (zero
    duplicates, every time); WITH replacement, the birthday-paradox
    probability of at least one duplicate in a same-size draw is >99.9%
    per trial, so requiring a duplicate on at least one of 20
    independent trials is not flaky."""
    size_mini_batch = dependencies.trainer_settings.size_mini_batch
    buffer = ReplayBuffer.of(dependencies.trainer_settings)
    distinct_experiences = [
        Experience.of(StatePong.empty(), ActionPong.STILL, StepReturn(state_new=None, is_terminal=False,
                                                                       is_fail=False, reward=float(i)))
        for i in range(size_mini_batch)
    ]
    for exp in distinct_experiences:
        buffer.add(exp)

    saw_a_duplicate = False
    for _ in range(20):
        mini_batch = buffer.sample_mini_batch()
        rewards = [exp.reward for exp in mini_batch]
        if len(set(rewards)) < len(rewards):
            saw_a_duplicate = True
            break

    assert saw_a_duplicate is True
