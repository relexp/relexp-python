"""Tests for src.core.gadget.training.weights.Weights.

Java reference: TWO near-duplicate Java classes are unified here per
ch9-analysis.md sections 4/9/10:

* core.foundation.gadget.training.Weights (used by the ch9 linear fitter --
  ``chapters.ch9.gradient_descent.WeightUpdaterLinear``/``OutPutCalculator``,
  tested directly by
  C:\\JavaCode\\relexp-java\\src\\test\\java\\chapters\\ch9\\TestWeights.java)
* core.nextlevelrl.radial_basis.Weights (used by ``RbfNetwork``, no
  dedicated Java test of its own -- exercised only indirectly through
  TestRbfNetwork.java)

The two Java classes differ only in:
  1. the ``allWithValue`` fill mechanism (a literal double vs. a
     ``DoubleSupplier``) -- every actual ch9 call site
     (``RbfNetwork.of(kernels, learningRate, nDim)``) passes a constant
     supplier returning 0.0, so a Python port needs only the
     literal-value form; no DoubleSupplier-equivalent overload is
     required by any chapter-9 caller (see ch9-test-notes.md).
  2. ``getArray()``/``getWeights()``'s copy-vs-alias semantics (the
     "training" class returns the live backing array; the "radial_basis"
     class returns a defensive copy). This port assumes the safer
     defensive-copy behavior for the unified class (idiomatic Python,
     avoids accidental aliasing bugs) -- flagged as a deliberate,
     documented deviation, not silently chosen.

This is a NEW module (ch9-analysis.md section 4: "no Python equivalent
exists yet"), assumed to live at
``src/core/gadget/training/weights.py`` (class ``Weights``), per
ch9-analysis.md section 9's suggested file list.
"""
import pytest

from src.core.gadget.training.weights import Weights


def test_all_zero_gives_the_requested_number_of_zeros():
    weights = Weights.all_zero(5)
    assert weights.size() == 5
    for i in range(5):
        assert weights.get(i) == pytest.approx(0.0)


def test_all_with_value_fills_every_slot_with_the_given_value():
    weights = Weights.all_with_value(5, 2.5)
    assert weights.size() == 5
    for i in range(5):
        assert weights.get(i) == pytest.approx(2.5)


def test_get_and_set_round_trip():
    weights = Weights.all_zero(3)
    weights.set(1, 2.5)
    assert weights.get(1) == pytest.approx(2.5)
    # untouched slots remain zero
    assert weights.get(0) == pytest.approx(0.0)
    assert weights.get(2) == pytest.approx(0.0)


def test_size():
    weights = Weights.all_zero(10)
    assert weights.size() == 10


def test_of_builds_weights_from_a_list():
    """core.foundation.gadget.training.Weights.of(List<Double>), used by
    TestOutPutCalculator.java to construct weights directly from literal
    values."""
    weights = Weights.of([1.0, 2.0])
    assert weights.size() == 2
    assert weights.get(0) == pytest.approx(1.0)
    assert weights.get(1) == pytest.approx(2.0)


def test_set_weights_bulk_updates_every_slot():
    """core.foundation.gadget.training.Weights.setWeights(double[]) /
    core.nextlevelrl.radial_basis.Weights.setWeights(double[]) -- used by
    RunnerPlotSingleRbf (rbf.setWeights(...)) and RbfNetwork.setWeights."""
    weights = Weights.all_zero(3)
    weights.set_weights([1.0, 2.0, 3.0])
    assert [weights.get(i) for i in range(3)] == pytest.approx([1.0, 2.0, 3.0])


def test_set_weights_rejects_mismatched_length():
    weights = Weights.all_zero(3)
    with pytest.raises(ValueError):
        weights.set_weights([1.0, 2.0])


def test_two_all_zero_instances_do_not_share_state():
    """Classic mutable-default-argument translation bug guard, per the
    same pattern already used for TrainData.empty()."""
    first = Weights.all_zero(3)
    second = Weights.all_zero(3)
    first.set(0, 9.0)
    assert second.get(0) == pytest.approx(0.0)
