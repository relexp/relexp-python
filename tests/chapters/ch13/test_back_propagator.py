"""Tests for chapters.ch13's ``BackPropagator`` -- MCTS backpropagation,
including the defensive-vs-normal backup regime switch.

Java reference: ``chapters.ch13.domain.searcher.workers.BackPropagator``
(C:\\JavaCode\\relexp-java\\src\\main\\java\\chapters\\ch13\\domain\\searcher\\workers\\BackPropagator.java).

Fixture (mirrors Java's ``TestBackPropagator`` exactly):
(root) -> (newNode) -> (simExp0) -> (simExp1), two variants sharing the
same (root, newNode) tree-node prefix but different simulation tails --
one ending non-fail (``up, up``, reaching maxHeight without falling), one
ending in a fail (``up`` then ``n`` while airborne).

``isAnyFail()`` (ch13-analysis.md section 6) checks BOTH the tree-node
portion of the path AND the simulation portion -- a fail ANYWHERE in
either phase triggers the defensive (lower discount, lower learning rate)
regime for the ENTIRE backprop of that path.

Assumed API: ``BackPropagator.of(searcher_parameters) -> BackPropagator``,
``back_propagator.update(path) -> bool`` (returns ``is_defensive_backup``)
(module ``src/chapters/ch13/domain/searcher/back_propagator.py``).
"""
import pytest

from src.chapters.ch13.domain.searcher.back_propagator import BackPropagator
from src.chapters.ch13.domain.searcher.path import Path
from src.chapters.ch13.factory.jumper.factory_experience_list import (
    experience_list_jumper_fail_end,
    experience_list_jumper_non_fail_end,
)
from src.chapters.ch13.factory.jumper.factory_searcher_parameters_jumper import test as searcher_parameters_test
from src.chapters.ch13.factory.jumper.factory_tree_jumper import tiny_tree

RETURN_ROOT_AND_CHILD_FOR_THREE_ONE_REWARDS = 3.0


@pytest.fixture
def back_propagator_and_paths():
    settings = searcher_parameters_test()
    back_propagator = BackPropagator.of(settings)
    tree = tiny_tree()
    new_node = tree.root.children[0]
    tree_nodes = [tree.root, new_node]

    exp_list_non_fail = experience_list_jumper_non_fail_end(new_node)
    path_non_fail = Path.of(list(tree_nodes), exp_list_non_fail)

    exp_list_fail = experience_list_jumper_fail_end(new_node)
    path_fail = Path.of(list(tree_nodes), exp_list_fail)

    return back_propagator, path_non_fail, path_fail


def _is_all_zero(values):
    return all(v == 0 for v in values)


def _is_all_pos(values):
    return all(v > 0 for v in values)


def test_non_fail_backup_is_not_defensive_and_matches_hand_computed_return(back_propagator_and_paths):
    back_propagator, path_non_fail, _ = back_propagator_and_paths
    values_before = path_non_fail.values_tree()

    is_defensive_backup = back_propagator.update(path_non_fail)

    values_after = path_non_fail.values_tree()

    assert is_defensive_backup is False
    assert _is_all_zero(values_before)
    assert len(values_after) == path_non_fail.length_nodes_tree()
    assert any(v == pytest.approx(RETURN_ROOT_AND_CHILD_FOR_THREE_ONE_REWARDS) for v in values_after)


def test_fail_backup_is_defensive_and_produces_different_values(back_propagator_and_paths):
    back_propagator, _, path_fail = back_propagator_and_paths
    values_before = path_fail.values_tree()

    is_defensive_backup = back_propagator.update(path_fail)

    values_after = path_fail.values_tree()

    assert is_defensive_backup is True
    assert _is_all_zero(values_before)
    assert len(values_after) == path_fail.length_nodes_tree()
    # The defensive backup's different (discount, learning-rate) pair must
    # produce different numbers than the non-fail backup for the SAME
    # underlying reward shape, due to the fail.
    assert not any(v == pytest.approx(RETURN_ROOT_AND_CHILD_FOR_THREE_ONE_REWARDS) for v in values_after)


def test_both_fail_and_non_fail_backup_accumulate_on_the_shared_nodes(back_propagator_and_paths):
    """Running the fail-path update THEN the non-fail-path update on top
    (both share the same root+child prefix) exercises Statistics.update's
    running-mean accumulation across two DIFFERENT return values landing
    on the SAME nodes -- must leave all tree values strictly positive."""
    back_propagator, path_non_fail, path_fail = back_propagator_and_paths

    is_defensive_backup_fail = back_propagator.update(path_fail)
    is_defensive_backup_non_fail = back_propagator.update(path_non_fail)
    values_after = path_fail.values_tree()

    assert is_defensive_backup_fail is True
    assert is_defensive_backup_non_fail is False
    assert _is_all_pos(values_after)


def test_defensive_backup_uses_discount_defensive_and_learning_rate_defensive_not_normal(back_propagator_and_paths):
    """RL-correctness guard: the defensive regime must use
    (discount_defensive, learning_rate_defensive), NOT accidentally fall
    back to (discount_normal, learning_rate_normal) -- with the shipped
    jumper test() settings (discount_normal=1.0, learning_rate_normal=1.0
    vs. discount_defensive=0.5, learning_rate_defensive=0.1), a defensive
    backup on a single-step-reward-3.0 root-child pair must NOT land on
    the plain (undiscounted, full-learning-rate) value of 3.0."""
    back_propagator, _, path_fail = back_propagator_and_paths
    back_propagator.update(path_fail)
    values_after = path_fail.values_tree()
    assert not any(v == pytest.approx(RETURN_ROOT_AND_CHILD_FOR_THREE_ONE_REWARDS) for v in values_after)
