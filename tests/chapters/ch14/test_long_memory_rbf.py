"""Tests for chapters.ch14's ``LongMemoryRbf`` -- an RBF network wrapping
``core.nextlevelrl.radial_basis.RbfNetwork`` (already ported), used as
the fitted "long memory" value estimator over the reduced
``(timeHit, deltaX)`` state.

Java reference: chapters.ch14.implem.pong_memory.LongMemoryRbf
(C:\\JavaCode\\relexp-java\\src\\main\\java\\chapters\\ch14\\implem\\pong_memory\\LongMemoryRbf.java),
translated from
C:\\JavaCode\\relexp-java\\src\\test\\java\\chapters\\ch14\\TestLongMemoryRbf.java.

Behavior to preserve (ch14-analysis.md sections 2/3/10): the kernel grid
has ``n_kernels_per_dimension ** 2`` kernels; a freshly-constructed
network reads ``0.0`` EVERYWHERE (matches the zero-weight-init assumption
``RunnerShallowPlannerFittedMemory`` relies on to represent "before
training" WITHOUT swapping in a separate ``LongMemoryZero`` -- see
``test_runner_smoke.py``); fitting a single point many times converges
the read there; fitting many random points against a simple
discontinuous step-function target produces reasonably accurate reads
elsewhere (excluding a small band around the discontinuity).

One of Java's 2 shipped ``@Disabled("time consuming")`` tests lives in
this file (``testFitUsingBuffer_AllStatesToFunction`` -- 10,000 fits over
100-sample mini-batches drawn from a 10,000-point buffer) and is ported
below but skipped, per the python-test-writer agent spec ("port them but
mark them skipped, do not delete"). Java's OTHER ``testFit_AllStatesToFunction``
(10,000 single-point fits, no buffer/mini-batch machinery) is NOT
``@Disabled`` in Java and is ported here as a normal (not skipped) test.

Assumed module paths: ``src/chapters/ch14/implem/pong_memory/long_memory_rbf.py``
(``LongMemoryRbf.of(memory_settings, env_settings) -> LongMemoryRbf``,
``.read(state_long: StateLongPong) -> float``, ``.fit(data: TrainData) ->
None`` (1-arg, always 1 epoch), ``.fit(data, n_fits) -> None`` (2-arg,
``n_fits`` is IGNORED -- always uses ``memory_settings.n_epochs``, per
ch14-analysis.md section 2), ``.memory`` attribute (the wrapped
``RbfNetwork``, exposed for ``.memory.weights.size()`` -- Java's
``getMemory().getWeights().size()``)),
``src/chapters/ch14/implem/pong/state_long_pong.py``,
``src/chapters/ch14/factory/factory_memory_settings.py`` (``for_test()``),
``src/chapters/ch14/factory/factory_pong_settings.py``,
``src/core/gadget/training/train_data.py`` (``TrainData``, already
ported).
"""
import random

import pytest

from src.chapters.ch14.factory.factory_memory_settings import for_test as memory_settings_for_test
from src.chapters.ch14.factory.factory_pong_settings import create as create_pong_settings
from src.chapters.ch14.implem.pong.state_long_pong import StateLongPong
from src.chapters.ch14.implem.pong_memory.long_memory_rbf import LongMemoryRbf
from src.core.gadget.training.train_data import TrainData

N_FITS = 1000
TOL_ONE = 0.001
TOL_MANY = 3
N_EVALS = 100
N_ITERATIONS_MANY = 10_000


@pytest.fixture
def pong_settings():
    return create_pong_settings()


@pytest.fixture
def memory_settings():
    return memory_settings_for_test()


@pytest.fixture
def memory(memory_settings, pong_settings):
    return LongMemoryRbf.of(memory_settings, pong_settings)


def _time_hit_random(pong_settings):
    return random.uniform(0, pong_settings.time_max_hit_bottom())


def _delta_x_random(pong_settings):
    return random.uniform(0, pong_settings.x_max())


def _fit_one_point(long_memory, time_hit, delta_x, v_target, n_fits):
    for _ in range(n_fits):
        data = TrainData.empty()
        data.add_list_in([time_hit, delta_x], v_target)
        long_memory.fit(data)


def _mocked_value(time_hit, delta_x):
    return -10.0 if time_hit < delta_x else 0.0


def test_create_memory_has_n_kernels_per_dimension_squared_kernels(memory, memory_settings):
    nk = memory_settings.n_kernels_per_dimension
    assert memory.memory.weights.size() == nk * nk


def test_read_any_is_zero_on_a_freshly_constructed_memory(memory, pong_settings):
    for _ in range(N_EVALS):
        time_hit = _time_hit_random(pong_settings)
        delta_x = _delta_x_random(pong_settings)
        assert memory.read(StateLongPong.of(time_hit, delta_x)) == pytest.approx(0.0)


def test_fit_one_state_converges_the_read_there(memory, pong_settings):
    time_hit = _time_hit_random(pong_settings)
    delta_x = _delta_x_random(pong_settings)
    v_target = -10
    _fit_one_point(memory, time_hit, delta_x, v_target, N_FITS)

    assert memory.read(StateLongPong.of(time_hit, delta_x)) == pytest.approx(v_target, abs=TOL_ONE)


def test_fit_all_states_to_step_function_produces_accurate_reads_away_from_the_discontinuity(memory, pong_settings):
    for _ in range(N_ITERATIONS_MANY):
        time_hit = _time_hit_random(pong_settings)
        delta_x = _delta_x_random(pong_settings)
        v_target = _mocked_value(time_hit, delta_x)
        _fit_one_point(memory, time_hit, delta_x, v_target, 1)

    for _ in range(N_EVALS):
        time_hit = _time_hit_random(pong_settings)
        delta_x = _delta_x_random(pong_settings)
        while abs(delta_x - time_hit) <= 0.1:
            delta_x = _delta_x_random(pong_settings)
        v_target = _mocked_value(time_hit, delta_x)
        read = memory.read(StateLongPong.of(time_hit, delta_x))
        assert read == pytest.approx(v_target, abs=TOL_MANY)


@pytest.mark.skip(reason="time consuming -- ported from Java's @Disabled(\"time consuming\") "
                          "TestLongMemoryRbf.testFitUsingBuffer_AllStatesToFunction")
def test_fit_using_buffer_all_states_to_function(memory, pong_settings):
    buffer_size = 10_000
    mb_size = 100
    n_fits = 1000

    buffer = TrainData.empty()
    for _ in range(buffer_size):
        time_hit = _time_hit_random(pong_settings)
        delta_x = _delta_x_random(pong_settings)
        v_target = _mocked_value(time_hit, delta_x)
        buffer.add_list_in([time_hit, delta_x], v_target)

    for _ in range(n_fits):
        mb = buffer.create_batch(mb_size)
        memory.fit(mb)

    for _ in range(N_EVALS):
        time_hit = _time_hit_random(pong_settings)
        delta_x = _delta_x_random(pong_settings)
        while abs(delta_x - time_hit) <= 0.1:
            delta_x = _delta_x_random(pong_settings)
        v_target = _mocked_value(time_hit, delta_x)
        read = memory.read(StateLongPong.of(time_hit, delta_x))
        assert read == pytest.approx(v_target, abs=TOL_MANY)
