"""Tests for chapters.ch13's ``Tree`` (folds Java's ``Tree``+``TreeInfo``,
see ``claude/translation/ch13-analysis.md`` section 9).

Java reference: ``chapters.ch13.domain.tree.Tree`` / ``TreeInfo``
(C:\\JavaCode\\relexp-java\\src\\main\\java\\chapters\\ch13\\domain\\tree\\).

``TestTree.testTreeProperties`` is the key ground-truth test for
``TreeInfo``'s (slightly non-obvious) node-counting recursion -- section 2's
analysis explicitly warns NOT to "clean up" ``number_of_nodes()``'s
recursion without re-verifying against this exact test: for
``FactoryTreeJumper.tinyTree()`` (1 root + 2 leaf children),
``number_of_nodes() == 3`` and ``depth() == 2``.

Also adds small direct tests for ``nodes_at_depth``/``min_value``/
``max_value``/``number_of_nodes_max_any_depth`` -- flagged in
ch13-analysis.md section 7 as animation-only in Java (hence untested there)
but simple pure functions worth having ground truth for.

Assumed API: ``Tree.root`` (stored), ``Tree.of(root) -> Tree``,
``tree.number_of_nodes() -> int``, ``tree.depth() -> int``,
``tree.nodes_at_depth(depth: int) -> list[Node]``,
``tree.number_of_nodes_max_any_depth() -> int``,
``tree.min_value() -> float``, ``tree.max_value() -> float``
(module ``src/chapters/ch13/domain/tree/tree.py``).
"""
import pytest

from src.chapters.ch13.factory.jumper.factory_tree_jumper import tiny_tree


@pytest.fixture
def tree():
    return tiny_tree()


def test_tree_properties(tree):
    assert tree.number_of_nodes() == 3
    assert tree.depth() == 2


def test_nodes_at_depth_zero_is_just_the_root(tree):
    nodes_at_root = tree.nodes_at_depth(0)
    assert nodes_at_root == [tree.root]


def test_nodes_at_depth_one_is_both_children(tree):
    nodes_at_depth_1 = tree.nodes_at_depth(1)
    assert len(nodes_at_depth_1) == 2
    assert set(nodes_at_depth_1) == set(tree.root.children)


def test_number_of_nodes_max_any_depth_is_the_widest_level(tree):
    # depth 0 has 1 node (root), depth 1 has 2 nodes (both children) -> max is 2.
    assert tree.number_of_nodes_max_any_depth() == 2


def test_min_and_max_value_reflect_node_statistics(tree):
    child0, child1 = tree.root.children
    child0.update(1.0, -5.0)
    child1.update(1.0, 5.0)

    assert tree.min_value() == pytest.approx(-5.0)
    assert tree.max_value() == pytest.approx(5.0)
