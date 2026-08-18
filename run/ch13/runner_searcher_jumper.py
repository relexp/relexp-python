"""Runs MCTS on the small, discrete jumper scenario -- the best entry
point for reading a whole search tree, since it stays small enough to
print/plot. Writes a Graphviz ``.dot`` file of the tree (best path drawn
thick) and prints the tree text and the resulting ``dot -Tpng`` command;
there is no matplotlib plotting for this scenario, matching Java.

Run via: python -m run.ch13.runner_searcher_jumper
"""
from __future__ import annotations

import pathlib
import time

from src.chapters.ch13.domain.searcher.optimal_path_extractor import OptimalPathExtractor
from src.chapters.ch13.domain.searcher.searcher import Searcher
from src.chapters.ch13.factory.jumper.factory_dependencies_jumper import runner as dependencies_runner
from src.chapters.ch13.factory.jumper.factory_tree_jumper import only_root
from src.chapters.ch13.factory.jumper.runner_settings import RunnerSettings
from src.chapters.ch13.plotting.dot_file_generator import DotFileGenerator

# HIGHEXP_NOTDEFBACKUP preset from Java's RunnerSearcherJumper.SETTING map.
DEFAULT_RUNNER_SETTINGS = RunnerSettings(uct_exploration=10.0, discount_defensive=1.0, learning_rate_defensive=1.0)
OUTPUT_DIR = pathlib.Path("pictures/ch13")


def main(max_iterations: int = 100, show: bool = False):
    dependencies = dependencies_runner(max_iterations, DEFAULT_RUNNER_SETTINGS)
    searcher = Searcher.of(dependencies)
    root = only_root()

    start = time.perf_counter()
    tree = searcher.search(root)
    print(f"Time (s): {time.perf_counter() - start:.2f}")

    path_extractor = OptimalPathExtractor.of(dependencies)
    path_nodes = path_extractor.extract(root).nodes

    generator = DotFileGenerator.init()
    text = generator.generate_dot(tree, path_nodes)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    out_file = OUTPUT_DIR / f"climb_mcts_{max_iterations}iter.dot"
    generator.write_to_file(str(out_file), text)

    if show:
        print("tree =", tree.to_string())
    print(f"dot -Tpng {out_file} -o {out_file.with_suffix('.png')}")

    return tree, path_nodes


if __name__ == "__main__":
    main(show=True)
