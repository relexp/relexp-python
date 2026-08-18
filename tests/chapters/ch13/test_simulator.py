"""Tests for chapters.ch13's ``Simulator`` -- MCTS rollout/simulation from
a tree node to a terminal state or depth cap, using a pluggable rollout
policy.

Java reference: ``chapters.ch13.domain.searcher.workers.Simulator``
(C:\\JavaCode\\relexp-java\\src\\main\\java\\chapters\\ch13\\domain\\searcher\\workers\\Simulator.java).

Simulation can end in different numbers of steps depending on the
(stochastic) rollout policy: jumper's rollout policy is uniform-random
over 2 actions, and choosing ``n`` while airborne (height > 0) ends the
simulation immediately in a fail. Starting from the tree's first child
(state height=1 after one ``up`` step from the root), one simulated step
that picks ``n`` fails immediately (path length 3); one that picks ``up``
continues (path length 4, since ``maxPos=3`` is then reached).

Assumed API: ``Simulator.of(environment, rollout_policy,
searcher_parameters) -> Simulator``, ``simulator.simulate(node_start,
path) -> Path`` (mutates ``path`` in place and returns it) (module
``src/chapters/ch13/domain/searcher/simulator.py``).
"""
from src.chapters.ch13.domain.searcher.path import Path
from src.chapters.ch13.domain.searcher.simulator import Simulator
from src.chapters.ch13.factory.jumper.factory_rollout_policy_jumper import rollout_policy
from src.chapters.ch13.factory.jumper.factory_searcher_parameters_jumper import test as searcher_parameters_test
from src.chapters.ch13.factory.jumper.factory_tree_jumper import tiny_tree
from src.chapters.ch13.factory.jumper.jumper_parameters_factory import produce
from src.chapters.ch13.implem.jumper.environment_jumper import EnvironmentJumper


def _make_simulator():
    environment = EnvironmentJumper.of(produce())
    settings = searcher_parameters_test()
    return Simulator.of(environment, rollout_policy, settings)


def _get_path(tree, start_node):
    path = Path.init()
    path.add_node(tree.root)
    path.add_node(start_node)
    return path


def test_one_simulation_step_ends_early_on_fail_or_continues_to_two_steps():
    tree = tiny_tree()
    simulator = _make_simulator()
    start_node = tree.root.children[0]
    path = _get_path(tree, start_node)

    length_before = path.length()
    path_new = simulator.simulate(start_node, path)
    length_after = path_new.length()

    assert length_before == 2
    assert length_after in (3, 4)


def test_many_simulations_are_genuinely_stochastic():
    """Coarse randomness sanity check (ported from Java's
    testManySimulations): running the rollout 100 times from the same
    start node must produce more than 2 distinct outcomes -- if the
    rollout policy were accidentally deterministic (e.g. always picking
    the same action), this would collapse to 1 or 2 distinct returns."""
    tree = tiny_tree()
    simulator = _make_simulator()
    start_node = tree.root.children[0]

    returns_seen = set()
    for _ in range(100):
        path = _get_path(tree, start_node)
        path_new = simulator.simulate(start_node, path)
        returns_seen.add(path_new.return_for_pos_in_path(0, 1.0))

    assert len(returns_seen) > 2
