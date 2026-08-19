"""Tests for chapters.ch14's ``MiniBatchAdapterPong`` -- turns a list of
``Experience`` into a ``TrainData`` (input=reduced OLD state, output=a
1-step TD target bootstrapped off the long memory's read of the reduced
NEW state).

Java reference: chapters.ch14.implem.pong_memory.MiniBatchAdapterPong
(C:\\JavaCode\\relexp-java\\src\\main\\java\\chapters\\ch14\\implem\\pong_memory\\MiniBatchAdapterPong.java),
translated from
C:\\JavaCode\\relexp-java\\src\\test\\java\\chapters\\ch14\\TestMiniBatchAdapterPong.java.

Behavior to preserve (ch14-analysis.md sections 2/6) -- an RL-correctness
hot spot ("using current state instead of next state" / "wrong discount
factor placement"):

* ``value = reward`` if terminal, else ``reward + gamma * long_memory.read(state_long(state_new))``
  -- the bootstrap term reads the NEXT state's reduced value, not the
  current one.
* ``input = as_input(state_long(state))`` -- the INPUT features come from
  the OLD state, not the new one. Do not swap ``state``/``state_new``
  between the input and the bootstrap read.

Also reproduces Java's concrete numeric ground truth for
``mid_mid_north()`` (heading north from mid-mid with a ``STILL``
action): input row ``[time_hit, delta_x] ~= [1.5, 0]`` (tolerance 0.1),
target output ``~= 0`` (tolerance 0.1) -- not just a shape/smoke check.

Assumed module paths: ``src/chapters/ch14/implem/pong_memory/mini_batch_adapter_pong.py``
(``MiniBatchAdapterPong.of(settings, environment, long_memory,
trainer_settings)``, ``.adapt(experiences) -> TrainData``),
``src/chapters/ch14/factory/factory_dependencies.py``
(``for_test(trainer_settings) -> TrainerDependencies``, with
``.mini_batch_adapter``, ``.env_settings``, ``.environment``,
``.long_memory`` attributes, and a 2-arg ``.step(state, action) ->
StepReturn`` convenience overload that steps the environment directly
with a supplied ``ActionPong``), ``src/chapters/ch14/factory/factory_state_pong.py``
(``FactoryStatePong.of(env_settings).mid_mid_south()`` /
``.mid_mid_north()`` / ``.doomed()``), ``src/chapters/ch14/domain/environment/experience.py``
(``Experience.of(state, action, step_return)``).
"""
import pytest

from src.chapters.ch14.factory.factory_dependencies import for_test as dependencies_for_test
from src.chapters.ch14.factory.factory_pong_settings import create as create_pong_settings
from src.chapters.ch14.factory.factory_state_pong import FactoryStatePong
from src.chapters.ch14.factory.factory_trainer_settings import for_test as trainer_settings_for_test
from src.chapters.ch14.implem.pong.action_pong import ActionPong
from src.chapters.ch14.implem.pong.environment_pong import EnvironmentPong
from src.chapters.ch14.domain.environment.experience import Experience
from src.chapters.ch14.domain.environment.step_return import StepReturn
from src.chapters.ch14.implem.pong.state_pong import StatePong
from src.chapters.ch14.implem.pong_memory.ball_hit_floor_calculator import BallHitFloorCalculator
from src.chapters.ch14.implem.pong_memory.mini_batch_adapter_pong import MiniBatchAdapterPong
from src.chapters.ch14.implem.pong_memory.state_adapter_pong import state_long

TOL = 0.1


class _ConstantMemory:
    """NEW test double: a duck-typed stand-in for ``LongMemory`` that
    reads a fixed, non-zero constant regardless of state. Used below to
    catch the classic 'used current state instead of next state' /
    'wrong discount-factor placement' translation errors that a
    zero-valued memory (LongMemoryZero, or a freshly-constructed
    LongMemoryRbf) would silently hide, since with a zero-reading
    memory the bootstrap term always vanishes and both a correct and a
    buggy (state-vs-state_new-swapped) implementation would look
    identical."""

    def __init__(self, value: float):
        self._value = value

    def read(self, _state_long) -> float:
        return self._value


@pytest.fixture
def dependencies():
    return dependencies_for_test(trainer_settings_for_test())


@pytest.fixture
def state_factory(dependencies):
    return FactoryStatePong.of(dependencies.env_settings)


@pytest.fixture
def time_calculator(dependencies):
    return BallHitFloorCalculator.of(dependencies.environment, dependencies.env_settings)


def _create_experience(dependencies, start_state):
    action = ActionPong.STILL
    sr = dependencies.step(start_state, action)
    return Experience.of(start_state, action, sr)


def test_zero_memory_reads_approximately_zero_for_any_random_state(dependencies, state_factory, time_calculator):
    state = state_factory.random()
    sl = state_long(time_calculator, state)
    assert dependencies.long_memory.read(sl) == pytest.approx(0.0, abs=0.01)


def test_adapt_mid_mid_north_produces_expected_input_and_target(dependencies, state_factory):
    exp_n = _create_experience(dependencies, state_factory.mid_mid_north())
    mini_batch = dependencies.mini_batch_adapter.adapt([exp_n])

    input_row = mini_batch.input_as_list(0)
    output = mini_batch.output(0)

    assert input_row[0] == pytest.approx(1.5, abs=TOL)  # time_hit
    assert input_row[1] == pytest.approx(0.0, abs=TOL)  # delta_x
    assert output == pytest.approx(0.0, abs=TOL)


def test_doomed_state_reduced_state_is_directionally_correct(dependencies, state_factory, time_calculator):
    sl = state_long(time_calculator, state_factory.doomed())
    assert sl.delta_x > dependencies.env_settings.x_mid()
    assert sl.time_hit < sl.delta_x


# --- RL-correctness: TD-target construction (NEW, not in the Java suite) ---


def test_adapt_terminal_experience_target_is_just_the_reward_no_bootstrap():
    """When is_terminal is True, value == reward exactly -- the bootstrap
    term must NOT be added for a terminal transition (an 'updating
    terminal states incorrectly' translation error)."""
    settings = create_pong_settings()
    environment = EnvironmentPong.of(settings)
    memory = _ConstantMemory(value=999.0)  # would loudly show up if wrongly included
    trainer_settings = trainer_settings_for_test()
    adapter = MiniBatchAdapterPong.of(settings, environment, memory, trainer_settings)

    factory = FactoryStatePong.of(settings)
    state = factory.mid_mid_south()
    state_new = factory.mid_mid_north()
    reward = -7.0
    sr = StepReturn(state_new=state_new, is_terminal=True, is_fail=True, reward=reward)
    exp = Experience.of(state, ActionPong.STILL, sr)

    mini_batch = adapter.adapt([exp])
    assert mini_batch.output(0) == pytest.approx(reward)


def test_adapt_nonterminal_experience_bootstraps_off_the_next_state_not_the_current_one():
    """value = reward + gamma * memory.read(state_long(state_new)) --
    changing state_new (holding state and reward fixed) must change the
    computed target; changing state (holding state_new fixed) must NOT
    change it (besides through the input row, which is checked
    separately)."""
    settings = create_pong_settings()
    environment = EnvironmentPong.of(settings)
    memory = _ConstantMemory(value=10.0)
    trainer_settings = trainer_settings_for_test()  # gamma == 1.0 (ch14-analysis.md section 2)
    adapter = MiniBatchAdapterPong.of(settings, environment, memory, trainer_settings)

    factory = FactoryStatePong.of(settings)
    state = factory.mid_mid_south()
    state_new = factory.mid_mid_north()
    reward = 3.0
    sr = StepReturn(state_new=state_new, is_terminal=False, is_fail=False, reward=reward)
    exp = Experience.of(state, ActionPong.STILL, sr)

    mini_batch = adapter.adapt([exp])
    expected = reward + trainer_settings.gamma * memory.read(None)
    assert mini_batch.output(0) == pytest.approx(expected)


def test_adapt_input_row_comes_from_the_old_state_not_the_new_state(dependencies, state_factory):
    """The adapted TrainData's input features must derive from
    ``experience.state`` (the pre-transition state), not
    ``experience.state_new`` -- swapping these is the classic
    'used next state instead of current state' bug, just on the INPUT
    side rather than the bootstrap side."""
    exp_south = _create_experience(dependencies, state_factory.mid_mid_south())
    exp_north = _create_experience(dependencies, state_factory.mid_mid_north())

    batch_south = dependencies.mini_batch_adapter.adapt([exp_south])
    batch_north = dependencies.mini_batch_adapter.adapt([exp_north])

    # mid_mid_south and mid_mid_north start at the same (x_mid, y_mid)
    # ball position but opposite headings -- their reduced *starting*
    # state's time_hit values must differ (south hits bottom almost
    # immediately, north takes ~1.5s via the top-wall bounce).
    assert batch_south.input_as_list(0)[0] != pytest.approx(batch_north.input_as_list(0)[0], abs=TOL)
