"""Tests for chapters.ch13's ``Selector`` -- UCT (Upper Confidence bound
applied to Trees) node selection.

Java reference: ``chapters.ch13.domain.searcher.workers.Selector``
(C:\\JavaCode\\relexp-java\\src\\main\\java\\chapters\\ch13\\domain\\searcher\\workers\\Selector.java).

UCT formula per child: ``value = +inf`` if the child is unvisited
(``count == 0``), else ``child_value + uct_exploration *
sqrt(log(parent_count) / child_count)``. Picks the max-value child among
the node's tried actions. ``select_greedy_from_tried_actions`` forces the
exploration constant to 0 (used only by ``OptimalPathExtractor`` --
"best known path" = pure exploitation).

Requires ``parent_count > 0`` (``log(0)`` is undefined) -- the Java
precondition is reproduced here by updating the root once before
selecting, exactly as Java's fixture does.

Java's ``childsZeroCountsValues``/``childsSameValues`` tests assert
"either child is acceptable" since Java's own tie-break order (HashMap/
stream ``.max()``) is not guaranteed deterministic
(ch13-analysis.md section 2) -- the Python port does not need to
replicate that specific tie-break, any deterministic-or-not ``max`` over
the child map is behaviorally equivalent.

Assumed API: ``Selector.of(searcher_parameters) -> Selector``,
``selector.select_from_tried_actions(node) -> Node``,
``selector.select_greedy_from_tried_actions(node) -> Node``
(module ``src/chapters/ch13/domain/searcher/selector.py``).
"""
import pytest

from src.chapters.ch13.domain.searcher.selector import Selector
from src.chapters.ch13.factory.jumper.factory_searcher_parameters_jumper import test as searcher_parameters_test
from src.chapters.ch13.factory.jumper.factory_tree_jumper import tiny_tree

LEARNING_RATE = 1.0


@pytest.fixture
def tree_and_selector():
    tree = tiny_tree()
    tree.root.update(LEARNING_RATE, 0)  # parent count must be > 0 for the UCT log term
    selector = Selector.of(searcher_parameters_test())
    return tree, selector


def _child(tree, index):
    return tree.root.children[index]


def test_child_zero_higher_value_wins(tree_and_selector):
    tree, selector = tree_and_selector
    _child(tree, 0).update(LEARNING_RATE, 20)
    _child(tree, 1).update(LEARNING_RATE, 10)
    best_child = selector.select_from_tried_actions(tree.root)
    assert best_child == _child(tree, 0)


def test_child_one_higher_value_wins(tree_and_selector):
    tree, selector = tree_and_selector
    _child(tree, 0).update(LEARNING_RATE, 10)
    _child(tree, 1).update(LEARNING_RATE, 20)
    best_child = selector.select_from_tried_actions(tree.root)
    assert best_child == _child(tree, 1)


def test_childs_zero_counts_values_either_is_acceptable(tree_and_selector):
    tree, selector = tree_and_selector
    best_child = selector.select_from_tried_actions(tree.root)
    assert best_child in (_child(tree, 0), _child(tree, 1))


def test_childs_same_values_either_is_acceptable(tree_and_selector):
    tree, selector = tree_and_selector
    _child(tree, 0).update(LEARNING_RATE, 10)
    _child(tree, 1).update(LEARNING_RATE, 10)
    best_child = selector.select_from_tried_actions(tree.root)
    assert best_child in (_child(tree, 0), _child(tree, 1))


def test_same_value_but_fewer_counts_favors_the_less_visited_child(tree_and_selector):
    """The exploration-bonus term must correctly favor the less-visited
    child when mean values tie: child 0 gets 2 updates of value 0 (count
    becomes 2), child 1 stays at 0 visits -- UCT's unvisited-child bonus
    (or the sqrt(log(parent)/count) term more generally) must select the
    LOWER-count child 1."""
    tree, selector = tree_and_selector
    _child(tree, 0).update(LEARNING_RATE, 0)
    _child(tree, 0).update(LEARNING_RATE, 0)
    best_child = selector.select_from_tried_actions(tree.root)
    assert best_child == _child(tree, 1)


def test_select_greedy_ignores_exploration_bonus(tree_and_selector):
    """select_greedy_from_tried_actions forces exploration=0, i.e. pure
    exploitation: with child 0's value higher but far fewer visits than
    child 1, greedy selection must still prefer child 0 purely on value,
    while regular UCT (high exploration setting) could prefer the
    less-visited child 1 instead."""
    tree, selector = tree_and_selector
    _child(tree, 0).update(LEARNING_RATE, 100)  # 1 visit, high value
    for _ in range(20):
        _child(tree, 1).update(LEARNING_RATE, 1)  # many visits, low value

    best_greedy = selector.select_greedy_from_tried_actions(tree.root)
    assert best_greedy == _child(tree, 0)
