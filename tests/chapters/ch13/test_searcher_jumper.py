"""End-to-end test for chapters.ch13's ``Searcher`` on the jumper scenario
-- the strongest single confirmation that the whole
select/expand/simulate/backpropagate MCTS loop actually converges to a
sensible policy, not just that individual pieces work in isolation.

Java reference: ``TestSearcherJumper``
(C:\\JavaCode\\relexp-java\\src\\test\\java\\chapters\\ch13\\TestSearcherJumper.java).
Runs the FULL search via ``FactoryDependenciesJumper.test()`` (100
iterations -- small enough to run literally, unlike lane_change's 50,000,
see ``test_searcher_lane.py``), asserts the resulting tree has more than 5
nodes and the LAST node on the extracted optimal path has ``height==3``
(i.e. the search successfully finds a path that climbs to ``max_height``).

Assumed API: ``Searcher.of(outer_dependencies) -> Searcher``,
``searcher.search(root) -> Tree`` (no animation parameter -- Java's
no-animation overload IS the only Python signature, per
ch13-analysis.md section 2/9), ``OptimalPathExtractor.of(outer_dependencies)
-> OptimalPathExtractor``, ``extractor.extract(root) -> Path``.
"""
from src.chapters.ch13.domain.searcher.optimal_path_extractor import OptimalPathExtractor
from src.chapters.ch13.domain.searcher.searcher import Searcher
from src.chapters.ch13.factory.jumper.factory_dependencies_jumper import test as dependencies_test
from src.chapters.ch13.factory.jumper.factory_tree_jumper import only_root


def test_search_finds_a_path_that_climbs_to_max_height():
    dependencies = dependencies_test()
    searcher = Searcher.of(dependencies)
    root = only_root()

    tree = searcher.search(root)
    size_tree = tree.number_of_nodes()

    path_extractor = OptimalPathExtractor.of(dependencies)
    nodes = path_extractor.extract(root).nodes

    assert size_tree > 5
    assert len(nodes) > 0
    assert nodes[-1].state().height == 3
