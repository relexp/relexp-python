"""Tests for ``src.core.util.math_util.discounted_sum``.

Java reference: core.learningutils.MyRewardListUtils.discountedSum(List<Double>, double)
(C:\\JavaCode\\relexp-java\\src\\main\\java\\core\\learningutils\\MyRewardListUtils.java)

    discountedSum(list, discountFactor):
        listDf = [discountFactor^0, discountFactor^1, ..., discountFactor^(n-1)]
        return dotProduct(list, listDf)

i.e. ``sum(list[i] * discountFactor**i for i in range(len(list)))`` -- a
plain 0-indexed discounted dot product, NOT pre-multiplied by any outer
factor. This is the only function from ``MyRewardListUtils`` needed by
chapter 6 (``MultiStepResultsGeneratorGrid`` calls it to build each
``MultiStepResultGrid.sum_rewards`` window, per ch6-analysis.md section 4)
-- ``getReturns``, ``discountedElements(Reverse)``, ``cumulativeSum`` are
not reachable from any ch6 code path and are intentionally NOT translated
here (CLAUDE.md: "do not translate unrelated core code").

Per ch6-analysis.md section 9, placed in ``src/core/util/math_util.py``
(extending the existing small-helpers module used by ``sigmoid``/``clip``)
rather than a new ``reward_util.py`` module -- a judgment call, but keeps
this repo's small generic numeric helpers in one place.
"""
import pytest

from src.core.util.math_util import discounted_sum


def test_discounted_sum_matches_the_java_docstrings_own_worked_example():
    """Java's own doc comment: [10,10,10], df=0.5 -> 10 + 5 + 2.5 = 17.5."""
    assert discounted_sum([10.0, 10.0, 10.0], 0.5) == pytest.approx(17.5)


def test_discounted_sum_with_discount_factor_one_is_a_plain_sum():
    assert discounted_sum([1.0, 2.0, 3.0, 4.0], 1.0) == pytest.approx(10.0)


def test_discounted_sum_weights_are_zero_indexed_not_pre_multiplied():
    """The FIRST element is weighted by gamma**0 == 1 (unscaled), not by
    gamma**1 -- a classic off-by-one translation bug this pins directly."""
    assert discounted_sum([5.0], 0.1) == pytest.approx(5.0)
    assert discounted_sum([0.0, 5.0], 0.5) == pytest.approx(2.5)  # 0*1 + 5*0.5


def test_discounted_sum_of_an_empty_list_is_zero():
    assert discounted_sum([], 0.5) == pytest.approx(0.0)


def test_discounted_sum_single_element_is_unscaled_regardless_of_gamma():
    for gamma in (0.0, 0.3, 1.0):
        assert discounted_sum([7.0], gamma) == pytest.approx(7.0)


def test_discounted_sum_with_gamma_zero_keeps_only_the_first_element():
    assert discounted_sum([3.0, 100.0, 100.0], 0.0) == pytest.approx(3.0)


def test_discounted_sum_matches_manual_geometric_weighting():
    values = [2.0, 4.0, 6.0, 8.0]
    gamma = 0.9
    expected = sum(v * gamma ** i for i, v in enumerate(values))
    assert discounted_sum(values, gamma) == pytest.approx(expected)
