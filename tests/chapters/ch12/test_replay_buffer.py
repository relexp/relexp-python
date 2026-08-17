"""Tests for chapters.ch12's ``ReplayBuffer``.

Java reference: chapters.ch12.domain.inv_pendulum.trainer.core.ReplayBuffer
(C:\\JavaCode\\relexp-java\\src\\main\\java\\chapters\\ch12\\domain\\inv_pendulum\\trainer\\core\\ReplayBuffer.java),
translated from
C:\\JavaCode\\relexp-java\\src\\test\\java\\chapters\\ch12\\TestReplayBuffer.java.

Behavior to preserve (ch12-analysis.md section 6): ``sample_mini_batch()``
samples ``min(size(), size_mini_batch)`` items WITH REPLACEMENT (duplicates
within one mini-batch are possible); ``maybe_delete_old_experience()``
removes exactly ONE uniformly-random element if the buffer is over
capacity (despite the "old" in the name, eviction is NOT FIFO); the buffer
is allowed to reach EXACTLY ``max_size_replay_buffer`` before the first
eviction triggers (``is_full() = size() > max``, strictly greater-than).

Per ch12-analysis.md sections 7/9/10: ``MiniBatch`` has no behavior beyond
a plain list (matching the same simplification already applied to
``MultiStepResults`` in chapters 6/11), so ``sample_mini_batch()`` here
returns a plain ``list[ExperiencePendulum]`` rather than a ``MiniBatch``
wrapper class -- ``TestMiniBatch.java`` is intentionally NOT ported as a
standalone file; its container-behavior checks (size, contains) are
subsumed by the plain-list assertions below.

Assumed module paths: ``src/chapters/ch12/domain/inv_pendulum/trainer/experience_pendulum.py``
(``ExperiencePendulum.of(state, action, step_return)``),
``src/chapters/ch12/domain/inv_pendulum/environment/step_return_pendulum.py``
(``StepReturnPendulum(state_new, is_fail, is_terminal, reward)``),
``src/chapters/ch12/domain/inv_pendulum/trainer/replay_buffer.py``
(``ReplayBuffer.of(dependencies)``, ``.add(experience)``, ``.size()``,
``.sample_mini_batch() -> list[ExperiencePendulum]``,
``.maybe_delete_old_experience()``).
"""
import pytest

from src.chapters.ch12.domain.inv_pendulum.environment.action_pendulum import ActionPendulum
from src.chapters.ch12.domain.inv_pendulum.environment.state_pendulum import StatePendulum
from src.chapters.ch12.domain.inv_pendulum.environment.step_return_pendulum import StepReturnPendulum
from src.chapters.ch12.domain.inv_pendulum.trainer.experience_pendulum import ExperiencePendulum
from src.chapters.ch12.domain.inv_pendulum.trainer.replay_buffer import ReplayBuffer
from src.chapters.ch12.factory.trainer_dependencies_factory import create_for_test

STEP_RETURN = StepReturnPendulum(
    state_new=StatePendulum.of_start(0.1, 0.0), is_fail=False, is_terminal=False, reward=0.0)
EXPERIENCE = ExperiencePendulum.of(StatePendulum.of_start(0.0, 0.0), ActionPendulum.N, STEP_RETURN)


@pytest.fixture
def dependencies():
    return create_for_test()


@pytest.fixture
def replay_buffer(dependencies):
    return ReplayBuffer.of(dependencies)


def test_size_starts_at_zero_and_grows_with_add(replay_buffer):
    assert replay_buffer.size() == 0
    replay_buffer.add(EXPERIENCE)
    assert replay_buffer.size() == 1


def test_sample_mini_batch_returns_exactly_size_mini_batch_items_once_full_enough(replay_buffer, dependencies):
    for _ in range(100):
        replay_buffer.add(EXPERIENCE)

    mini_batch = replay_buffer.sample_mini_batch()
    assert mini_batch is not None
    assert len(mini_batch) == dependencies.trainer_parameters.size_mini_batch


def test_sample_mini_batch_never_exceeds_buffer_size_when_buffer_is_smaller_than_mini_batch(
        replay_buffer, dependencies):
    replay_buffer.add(EXPERIENCE)
    mini_batch = replay_buffer.sample_mini_batch()
    assert len(mini_batch) == min(replay_buffer.size(), dependencies.trainer_parameters.size_mini_batch)


def test_add_then_sample_contains_the_added_experience(replay_buffer):
    replay_buffer.add(EXPERIENCE)
    assert EXPERIENCE in replay_buffer.sample_mini_batch()


def test_maybe_delete_old_experience_brings_size_back_down_to_exactly_the_max(replay_buffer, dependencies):
    max_size = dependencies.trainer_parameters.max_size_replay_buffer
    for _ in range(max_size + 1):
        replay_buffer.add(EXPERIENCE)
    assert replay_buffer.size() == max_size + 1

    replay_buffer.maybe_delete_old_experience()
    assert replay_buffer.size() == max_size


def test_buffer_is_allowed_to_reach_exactly_max_size_without_eviction(replay_buffer, dependencies):
    """isFull() is strictly-greater-than: at EXACTLY max_size_replay_buffer,
    maybe_delete_old_experience() must be a no-op."""
    max_size = dependencies.trainer_parameters.max_size_replay_buffer
    for _ in range(max_size):
        replay_buffer.add(EXPERIENCE)
    assert replay_buffer.size() == max_size

    replay_buffer.maybe_delete_old_experience()
    assert replay_buffer.size() == max_size
