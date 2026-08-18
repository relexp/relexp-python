"""End-to-end test for chapters.ch13's ``Searcher`` on the lane_change
scenario -- confirms the search actually learns to steer toward the
desired lane position, not just that individual pieces work in isolation.

Java reference: ``TestSearcherLane``
(C:\\JavaCode\\relexp-java\\src\\test\\java\\chapters\\ch13\\TestSearcherLane.java),
which runs ``FactoryDependenciesLaneChange.laneTest()`` = 50,000 MCTS
iterations.

DELIBERATE DEVIATION FROM JAVA (documented per
``claude/translation/ch13-analysis.md`` sections 7/10 and the
python-test-writer role instructions): 50,000 iterations of a hand-rolled
Python MCTS loop is far too slow for a routine unit test (Java's
JIT-compiled equivalent tolerates this; a pure-Python interpreter loop
does not). This test uses ``MAX_ITERATIONS = 8_000`` instead -- roughly
1/6th of Java's count -- while preserving the exact same behavioral
assertions Java checks: tree size > 5, and the optimal path's final node
has ``y`` within 0.5 of the target ``y_pos_desired = -3.0``.

FLAKINESS HISTORY (see ``claude/translation/ch13-fix-log.md`` for the full
investigation): 3,000 iterations was the original starting point but
proved genuinely flaky -- 4/20 repeated runs failed, all with the search
converging on a *failing* terminal state at y=0.35 (off the road) instead
of continuing to explore toward the target lane. This is a real UCT
convergence problem at that iteration count, not a bad assertion, so
python-fixer raised ``MAX_ITERATIONS`` to 8,000 rather than loosening the
0.5 tolerance or the ``> 5`` tree-size assertion (both come directly from
the Java reference). 8,000 iterations passed 40/40 repeated runs. The
80%-favor-ZERO rollout policy
(``factory_rollout_policy_lane_change.zero_or_random``) further stabilizes
convergence. If this proves flaky again, raise ``MAX_ITERATIONS`` further
(document the new count and evidence here) rather than loosen the
assertions.

Assumed API: same as ``test_searcher_jumper.py``. ``SearcherParameters``
is assumed immutable-with-copy per the Java ``@With``-annotated record
(``dataclasses.replace``-friendly); this test builds its reduced-iteration
settings by taking ``factory_searcher_settings_lane_change.test()``'s
result and overriding only ``max_iterations``. ``OuterDependencies`` is
assumed to be a plain dataclass with fields ``searcher_settings,
environment, name_function, rollout_policy`` (Java's record field order),
constructible directly with those 4 keyword arguments (no Lombok-style
builder needed in Python).
"""
import dataclasses

from src.chapters.ch13.domain.searcher.optimal_path_extractor import OptimalPathExtractor
from src.chapters.ch13.domain.searcher.outer_dependencies import OuterDependencies
from src.chapters.ch13.domain.searcher.searcher import Searcher
from src.chapters.ch13.factory.lane_change.factory_dependencies_lane_change import lane_test as dependencies_lane_test
from src.chapters.ch13.factory.lane_change.factory_tree_lane_change import only_root

MAX_ITERATIONS = 8_000
Y_POS_DESIRED = -3.0
Y_TOLERANCE = 0.5


def _reduced_iteration_dependencies():
    dependencies = dependencies_lane_test()
    reduced_settings = dataclasses.replace(dependencies.searcher_settings, max_iterations=MAX_ITERATIONS)
    return OuterDependencies(
        searcher_settings=reduced_settings,
        environment=dependencies.environment,
        name_function=dependencies.name_function,
        rollout_policy=dependencies.rollout_policy,
    )


def test_search_finds_a_path_that_approaches_the_desired_y_position():
    dependencies = _reduced_iteration_dependencies()
    searcher = Searcher.of(dependencies)
    root = only_root()

    tree = searcher.search(root)
    size_tree = tree.number_of_nodes()

    path_extractor = OptimalPathExtractor.of(dependencies)
    nodes = path_extractor.extract(root).nodes

    assert size_tree > 5
    assert len(nodes) > 0
    assert abs(nodes[-1].state().y - Y_POS_DESIRED) <= Y_TOLERANCE
