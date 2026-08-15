"""Tests for src.core.gadget.training.train_data_err.TrainDataErr.

Java reference: core.foundation.gadget.training.TrainDataErr
(C:\\JavaCode\\relexp-java\\src\\main\\java\\core\\foundation\\gadget\\training\\TrainDataErr.java) --
a thin delegating wrapper around TrainData that relabels the per-sample
scalar as an "error" rather than an "output" (error and output are never
both present at once). No dedicated Java test exists for this class
(exercised only indirectly through TestActivations.java/TestRbfNetwork.java).

NOTE: unlike the ch9-specific gradient_descent/factory/plotting modules,
this module was found ALREADY IMPLEMENTED in the repository (see
ch9-conversion-notes.md "Key decision 2") while writing these tests --
ported as a real (if thin) dataclass wrapper around TrainData at
``src/core/gadget/training/train_data_err.py``, chosen over folding
error-handling directly into TrainData so call sites reading ``.error(i)``
keep correct vocabulary. Added here for direct coverage since it had
none yet, only indirect exercise via test_activations.py.
"""
import pytest

from src.core.gadget.training.train_data_err import TrainDataErr


def test_empty_has_zero_samples():
    data = TrainDataErr.empty()
    assert data.n_samples() == 0
    assert data.is_empty()


def test_of_builds_from_inputs_and_errors():
    data = TrainDataErr.of([[1.0], [3.0]], [0.5, -0.5])
    assert data.n_samples() == 2
    assert data.input_as_list(0) == pytest.approx([1.0])
    assert data.error(0) == pytest.approx(0.5)
    assert data.error(1) == pytest.approx(-0.5)


def test_errors_accessor_matches_error_by_index():
    data = TrainDataErr.of([[1.0], [3.0]], [0.5, -0.5])
    assert list(data.errors()) == pytest.approx([0.5, -0.5])


def test_inputs_accessor_matches_input_as_list_by_index():
    data = TrainDataErr.of([[1.0], [3.0]], [0.5, -0.5])
    actual = list(data.inputs())
    expected = [[1.0], [3.0]]
    assert len(actual) == len(expected)
    for actual_row, expected_row in zip(actual, expected):
        assert actual_row == pytest.approx(expected_row)


def test_add_list_in_appends_input_and_error():
    data = TrainDataErr.empty()
    data.add_list_in([2.0], 1.5)
    assert data.n_samples() == 1
    assert data.input_as_list(0) == pytest.approx([2.0])
    assert data.error(0) == pytest.approx(1.5)


def test_create_batch_returns_the_requested_sample_count():
    data = TrainDataErr.of([[0.0], [1.0], [2.0], [3.0]], [1.0, 2.0, 3.0, 4.0])
    batch = data.create_batch(2)
    assert batch.n_samples() == 2


def test_two_empty_instances_do_not_share_state():
    first = TrainDataErr.empty()
    second = TrainDataErr.empty()
    first.add_list_in([1.0], 1.0)
    assert second.n_samples() == 0
