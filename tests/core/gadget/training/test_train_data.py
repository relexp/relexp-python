"""Tests for src.core.gadget.training.train_data.TrainData.

Java reference: core.foundation.gadget.training.TrainData
(C:\\JavaCode\\relexp-java\\src\\main\\java\\core\\foundation\\gadget\\training\\TrainData.java)

Only the subset ch2 actually uses is specified here (per ch2-analysis.md
section 4): ``empty()``, ``add_list_in(input, output)``, ``n_samples()``,
``input_as_list(i)``, ``output(i)``. ``create_batch`` (depends on
RandUtil.randomIndices, unused by ch2) and ``clear``/``to_string`` are
intentionally not required by these tests.
"""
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
