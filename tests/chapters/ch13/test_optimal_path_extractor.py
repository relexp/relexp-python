"""NEW tests for chapters.ch13's ``OptimalPathExtractor`` in isolation.

Java reference: ``chapters.ch13.domain.searcher.path.OptimalPathExtractor``
(C:\\JavaCode\\relexp-java\\src\\main\\java\\chapters\\ch13\\domain\\searcher\\path\\OptimalPathExtractor.java).
Per ``claude/translation/ch13-analysis.md`` section 7, no Java test
exercises ``OptimalPathExtractor`` in isolation -- it is only exercised
indirectly via the two full ``TestSearcher*`` end-to-end tests. This is a
NEW, small, direct test of its "walk the tree greedily (exploration=0)
while non-terminal and fully-expanded" policy, since it is genuinely
important, well-defined algorithmic behavior (the extracted "best known
path" reported by every runner) worth having isolated ground truth for.

``extract(root)`` repeatedly calls ``select_greedy_from_tried_actions``
(UCT with exploration forced to 0, i.e. pure exploitation on mean value)
while the current node is non-terminal AND fully expanded
(``not is_leaf()``) -- extraction stops the instant it reaches a node that
still has an untried action, even if it already has some tried children.

Assumed API: ``OptimalPathExtractor.of(outer_dependencies) ->
OptimalPathExtractor``, ``extractor.extract(root) -> Path`` (a ``Path``
whose ``.nodes`` is the greedy best-known path, no simulation component).
``OuterDependencies`` only needs ``searcher_settings`` populated for
``extract`` (it only builds a ``Selector`` from it) -- the other three
fields are irrelevant to this algorithm and left as ``None`` dummies here.
"""
from src.chapters.ch13.domain.searcher.optimal_path_extractor import OptimalPathExtractor
from src.chapters.ch13.domain.searcher.outer_dependencies import OuterDependencies
from src.chapters.ch13.factory.jumper.factory_searcher_parameters_jumper import test as searcher_parameters_test
from src.chapters.ch13.factory.jumper.factory_tree_jumper import tiny_tree

LEARNING_RATE = 1.0


def _dependencies_with_settings(settings):
    return OuterDependencies(
        searcher_settings=settings,
        environment=None,
        name_function=None,
        rollout_policy=None,
    )


def test_extract_stops_at_a_leaf_and_picks_the_higher_value_child():
    tree = tiny_tree()
    tree.root.update(LEARNING_RATE, 0)  # parent count must be > 0 for the UCT log term
    child0, child1 = tree.root.children
    child0.update(LEARNING_RATE, 5.0)
    child1.update(LEARNING_RATE, 1.0)

    dependencies = _dependencies_with_settings(searcher_parameters_test())
    extractor = OptimalPathExtractor.of(dependencies)
    path = extractor.extract(tree.root)

    # Both children are themselves leaves (0 of their own 2 actions tried)
    # -- extraction must stop right after picking the better one.
    assert path.nodes == [child0]


def test_extract_prefers_the_other_child_when_it_has_the_higher_value():
    tree = tiny_tree()
    tree.root.update(LEARNING_RATE, 0)  # parent count must be > 0 for the UCT log term
    child0, child1 = tree.root.children
    child0.update(LEARNING_RATE, 1.0)
    child1.update(LEARNING_RATE, 5.0)

    dependencies = _dependencies_with_settings(searcher_parameters_test())
    extractor = OptimalPathExtractor.of(dependencies)
    path = extractor.extract(tree.root)

    assert path.nodes == [child1]


def test_extract_continues_through_a_fully_expanded_non_terminal_node():
    """If the chosen child is itself non-terminal and fully expanded
    (not a leaf), extraction must keep walking greedily into its
    children too, not stop early."""
    from src.chapters.ch13.domain.environment.experience import Experience
    from src.chapters.ch13.domain.tree.node import Node
    from src.chapters.ch13.implem.jumper.action_jumper import ActionJumper
    from src.chapters.ch13.implem.jumper.environment_jumper import EnvironmentJumper
    from src.chapters.ch13.factory.jumper.jumper_parameters_factory import produce

    tree = tiny_tree()
    tree.root.update(LEARNING_RATE, 0)  # parent count must be > 0 for the UCT log term
    child0, child1 = tree.root.children
    child0.update(LEARNING_RATE, 5.0)
    child1.update(LEARNING_RATE, 1.0)

    # Fully expand child0 with both jumper actions so it is no longer a leaf.
    environment = EnvironmentJumper.of(produce())
    for action in ActionJumper.actions():
        step_return = environment.step(child0.state(), action)
        grandchild = Node.of(f"gc-{action}", child0, Experience.of(child0.state(), action, step_return),
                              ActionJumper.actions())
        child0.add_child(grandchild)
    # UP keeps this specific fixture non-terminal ((1,1) -> (2,2), a coin
    # cell); N while airborne would fail/terminate immediately. Pick the
    # non-terminal one explicitly rather than relying on child order.
    best_grandchild = child0.child_for_action(ActionJumper.UP)
    other_grandchild = child0.child_for_action(ActionJumper.N)
    # Both grandchildren must have at least one visit (count > 0) before
    # greedy selection compares them by value: per Selector._value_uct
    # (a faithful port of Java's Selector.valueUct), an unvisited child
    # (count == 0) always scores +inf regardless of the exploration
    # constant -- including under select_greedy_from_tried_actions, which
    # only zeroes the exploration *coefficient*, not this branch. Leaving
    # other_grandchild at its initial count=0 would make it win by that
    # infinite-value rule irrespective of best_grandchild's value, which
    # is not what this test means to exercise.
    other_grandchild.update(LEARNING_RATE, 0.0)
    best_grandchild.update(LEARNING_RATE, 9.0)

    dependencies = _dependencies_with_settings(searcher_parameters_test())
    extractor = OptimalPathExtractor.of(dependencies)
    path = extractor.extract(tree.root)

    assert path.nodes[0] == child0
    assert len(path.nodes) >= 2
    assert path.nodes[1] == best_grandchild
