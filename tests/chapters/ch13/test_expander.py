"""Tests for chapters.ch13's ``Expander`` -- MCTS tree expansion (pick a
uniformly random untried action, step the environment, attach the new
child node to the tree).

Java reference: ``chapters.ch13.domain.searcher.workers.Expander``
(C:\\JavaCode\\relexp-java\\src\\main\\java\\chapters\\ch13\\domain\\searcher\\workers\\Expander.java).

Assumed API: ``Expander.of(environment, name_function) -> Expander``,
``expander.expand(node) -> Node`` (module
``src/chapters/ch13/domain/searcher/expander.py``).
"""
from src.chapters.ch13.domain.searcher.expander import Expander
from src.chapters.ch13.factory.jumper.factory_name_function_jumper import rand_3_digit_climber
from src.chapters.ch13.factory.jumper.factory_tree_jumper import tiny_tree
from src.chapters.ch13.factory.jumper.jumper_parameters_factory import produce
from src.chapters.ch13.implem.jumper.action_jumper import ActionJumper
from src.chapters.ch13.implem.jumper.environment_jumper import EnvironmentJumper


def test_expand_adds_exactly_one_child_and_grows_the_tree_by_one_node():
    environment = EnvironmentJumper.of(produce())
    tree = tiny_tree()
    expander = Expander.of(environment, rand_3_digit_climber)

    leaf_node = tree.root.children[0]
    n_children_leaf_before = len(leaf_node.children)
    n_nodes_before = tree.number_of_nodes()

    new_node = expander.expand(leaf_node)

    n_children_leaf_after = len(leaf_node.children)
    n_nodes_after = tree.number_of_nodes()

    assert n_children_leaf_after == n_children_leaf_before + 1
    assert new_node.parent == leaf_node
    assert new_node.is_leaf() is True
    assert new_node.action() in (ActionJumper.UP, ActionJumper.N)
    assert n_nodes_after == n_nodes_before + 1
