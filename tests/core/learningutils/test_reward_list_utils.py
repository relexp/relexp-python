"""Tests for the NEW core package ``src.core.learningutils.reward_list_utils``.

Java reference: ``core.learningutils.MyRewardListUtils``
(C:\\JavaCode\\relexp-java\\src\\main\\java\\core\\learningutils\\MyRewardListUtils.java).

Only two of the five Java methods are exercised by chapter 13's production
code path (``PathInfo.returns``/``returnForPosInPath``, see
``claude/translation/ch13-analysis.md`` sections 4 and 6):

* ``discountedElements(rewards, discount)`` -- element-wise
  ``reward[i] * discount**i``, 0-indexed from the START of whatever list is
  passed in (the caller controls what "start" means -- this is what makes
  ``PathInfo.returns()`` vs ``PathInfo.returnForPosInPath()`` diverge, see
  ``test_path.py``'s
  ``test_returns_uses_absolute_position_discounting_not_position_relative``).
* ``getReturns(rewardsDiscounted)`` -- reverse/suffix cumulative sum:
  ``returns[i] = sum(rewardsDiscounted[i:])``.

``discountedSum`` is intentionally NOT re-added here -- it already exists as
``src.core.util.math_util.discounted_sum`` (see
``tests/core/util/test_discounted_sum.py``); ``cumulativeSum`` and
``discountedElementsReverse`` are not used anywhere in chapter 13 and are not
required.

Assumed module path: ``src/core/learningutils/reward_list_utils.py`` with
``discounted_elements(rewards: Sequence[float], discount: float) -> list[float]``
and ``get_returns(discounted_rewards: Sequence[float]) -> list[float]``.
"""
import pytest

from src.core.learningutils.reward_list_utils import discounted_elements, get_returns


# ---------------------------------------------------------------------------
# discounted_elements -- matches MyRewardListUtils.discountedElements exactly,
# including its own doc example: [1, 10, 10], df=0.5 -> [1, 5, 2.5].
# ---------------------------------------------------------------------------


def test_discounted_elements_matches_java_doc_example():
    result = discounted_elements([1.0, 10.0, 10.0], 0.5)
    assert result == pytest.approx([1.0, 5.0, 2.5])


def test_discounted_elements_first_element_is_unscaled():
    """discount**0 == 1 regardless of the discount value -- the first
    element of the list is never itself discounted."""
    for discount in (0.0, 0.25, 0.5, 1.0):
        result = discounted_elements([7.0, 1.0, 1.0], discount)
        assert result[0] == pytest.approx(7.0)


def test_discounted_elements_with_discount_one_is_identity():
    rewards = [3.0, -2.0, 5.5, 0.0]
    assert discounted_elements(rewards, 1.0) == pytest.approx(rewards)


def test_discounted_elements_with_discount_zero_zeroes_out_everything_but_first():
    result = discounted_elements([4.0, 4.0, 4.0], 0.0)
    assert result == pytest.approx([4.0, 0.0, 0.0])


def test_discounted_elements_empty_list_is_empty():
    assert discounted_elements([], 0.5) == []


def test_discounted_elements_powers_of_discount_are_applied_by_position():
    discount = 0.5
    rewards = [1.0, 1.0, 1.0, 1.0]
    result = discounted_elements(rewards, discount)
    expected = [discount**i for i in range(len(rewards))]
    assert result == pytest.approx(expected)


# ---------------------------------------------------------------------------
# get_returns -- matches MyRewardListUtils.getReturns's own doc example:
# rewards=[0,1,1] => returns=[2,2,1].
# ---------------------------------------------------------------------------


def test_get_returns_matches_java_doc_example():
    assert get_returns([0.0, 1.0, 1.0]) == pytest.approx([2.0, 2.0, 1.0])


def test_get_returns_is_reverse_suffix_cumulative_sum():
    values = [1.0, 2.0, 3.0, 4.0]
    result = get_returns(values)
    # returns[i] = sum(values[i:])
    expected = [sum(values[i:]) for i in range(len(values))]
    assert result == pytest.approx(expected)


def test_get_returns_last_element_equals_last_reward():
    result = get_returns([5.0, -1.0, 2.0])
    assert result[-1] == pytest.approx(2.0)


def test_get_returns_first_element_equals_total_sum():
    values = [1.0, -3.0, 4.0, 2.0]
    result = get_returns(values)
    assert result[0] == pytest.approx(sum(values))


def test_get_returns_single_element():
    assert get_returns([9.0]) == pytest.approx([9.0])


def test_get_returns_empty_list_is_empty():
    assert get_returns([]) == []


# ---------------------------------------------------------------------------
# Composed usage, exactly how PathInfo.returns(discount) uses both
# functions together: discounted_elements(rewards, discount) then
# get_returns(...) on the result.
# ---------------------------------------------------------------------------


def test_composed_discounted_elements_then_get_returns_hand_computed():
    """rewards=[2,3,4], discount=0.5:
    discounted_elements -> [2*1, 3*0.5, 4*0.25] = [2.0, 1.5, 1.0]
    get_returns (suffix sum) -> [2.0+1.5+1.0, 1.5+1.0, 1.0] = [4.5, 2.5, 1.0]
    """
    rewards = [2.0, 3.0, 4.0]
    discounted = discounted_elements(rewards, 0.5)
    returns = get_returns(discounted)
    assert returns == pytest.approx([4.5, 2.5, 1.0])
