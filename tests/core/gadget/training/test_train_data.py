"""Tests for src.core.gadget.training.train_data.TrainData.

Java reference: core.foundation.gadget.training.TrainData
(C:\\JavaCode\\relexp-java\\src\\main\\java\\core\\foundation\\gadget\\training\\TrainData.java)

Only the subset ch2 actually uses is specified here (per ch2-analysis.md
section 4): ``empty()``, ``add_list_in(input, output)``, ``n_samples()``,
``input_as_list(i)``, ``output(i)``. ``create_batch`` (depends on
RandUtil.randomIndices, unused by ch2) and ``clear``/``to_string`` are
intentionally not required by these tests.

EXTENSION (ch9-analysis.md section 4/9): chapter 9's
``LinearFitter``/``WeightUpdaterLinear``/``RbfNetwork`` additionally need
``create_batch(k)`` (Java: ``TrainData.createBatch(int len)``, backed by
``RandUtil.randomIndices`` -- a without-replacement, unique-index sample,
NOT sampling with replacement and NOT a contiguous slice) and
``inputs_as_list_list()`` (Java: ``TrainData.inputsAsListList()``, all
inputs as a list of lists -- used by
``LinearFitter.fitAndReturnErrorPerEpoch``'s full-data-set error
calculation). The tests below extend this file rather than replacing it;
none of the tests above were modified.
"""
import random

import pytest

from src.core.gadget.training.train_data import TrainData


def test_empty_has_zero_samples():
    data = TrainData.empty()
    assert data.n_samples() == 0


def test_add_list_in_appends_input_and_output():
    data = TrainData.empty()
    data.add_list_in([1.0, 2.0], 3.0)
    assert data.n_samples() == 1
    assert data.input_as_list(0) == pytest.approx([1.0, 2.0])
    assert data.output(0) == pytest.approx(3.0)


def test_add_list_in_multiple_samples_preserves_order():
    data = TrainData.empty()
    data.add_list_in([-10.0], 0.0)
    data.add_list_in([0.0], 0.5)
    data.add_list_in([10.0], 1.0)
    assert data.n_samples() == 3
    assert [data.input_as_list(i)[0] for i in range(3)] == pytest.approx([-10.0, 0.0, 10.0])
    assert [data.output(i) for i in range(3)] == pytest.approx([0.0, 0.5, 1.0])


def test_two_empty_instances_do_not_share_state():
    """Java's TrainData.empty() creates a fresh ArrayList each call; a
    Python translation using a mutable default argument would leak state
    across instances, a classic translation bug this test catches."""
    first = TrainData.empty()
    second = TrainData.empty()
    first.add_list_in([1.0], 1.0)
    assert second.n_samples() == 0


# ---------------------------------------------------------------------------
# create_batch(k) -- ch9-analysis.md sections 4/6
# ---------------------------------------------------------------------------


def _five_point_data() -> TrainData:
    data = TrainData.empty()
    for x, y in [(0.1, 6.0), (0.3, 8.0), (0.5, 10.0), (0.8, 13.0), (1.0, 15.0)]:
        data.add_list_in([x], y)
    return data


def test_create_batch_returns_the_requested_number_of_samples():
    data = _five_point_data()
    batch = data.create_batch(3)
    assert batch.n_samples() == 3


def test_create_batch_of_full_size_uses_every_sample_without_duplicates():
    """With batch size == n_samples, every original sample must appear
    exactly once (a without-replacement sample of the whole data set),
    order aside -- this would fail for a with-replacement or
    contiguous-slice-with-duplication implementation."""
    data = _five_point_data()
    batch = data.create_batch(data.n_samples())
    assert batch.n_samples() == 5
    assert sorted(x[0] for x in batch.inputs) == pytest.approx(sorted(x[0] for x in data.inputs))
    assert sorted(batch.outputs) == pytest.approx(sorted(data.outputs))


def test_create_batch_samples_without_replacement():
    """Every element drawn into one batch must be a distinct original
    sample -- reject any implementation that samples indices with
    replacement (which could duplicate a point and drop another)."""
    data = _five_point_data()
    random.seed(0)
    for _ in range(20):
        batch = data.create_batch(data.n_samples())
        xs = [x[0] for x in batch.inputs]
        assert len(xs) == len(set(xs)), "batch contains a duplicated sample"


def test_create_batch_preserves_input_output_pairing():
    """Each (input, output) pair drawn into the batch must match one of
    the original pairs exactly -- guards against a translation bug that
    shuffles inputs and outputs independently."""
    data = _five_point_data()
    batch = data.create_batch(data.n_samples())
    original_pairs = {(x[0], y) for x, y in zip(data.inputs, data.outputs)}
    batch_pairs = {(x[0], y) for x, y in zip(batch.inputs, batch.outputs)}
    assert batch_pairs == original_pairs


def test_create_batch_does_not_mutate_the_source_data():
    data = _five_point_data()
    data.create_batch(2)
    assert data.n_samples() == 5


# ---------------------------------------------------------------------------
# inputs_as_list_list() -- ch9-analysis.md sections 4/6
# ---------------------------------------------------------------------------


def test_inputs_as_list_list_returns_all_inputs_in_order():
    data = _five_point_data()
    expected = [[0.1], [0.3], [0.5], [0.8], [1.0]]
    actual = data.inputs_as_list_list()
    assert len(actual) == len(expected)
    for actual_row, expected_row in zip(actual, expected):
        assert actual_row == pytest.approx(expected_row)


def test_inputs_as_list_list_on_empty_data_is_empty():
    data = TrainData.empty()
    assert data.inputs_as_list_list() == []
