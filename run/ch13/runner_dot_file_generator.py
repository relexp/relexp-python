"""No search at all -- builds the jumper scenario's fixed 2-child
``tiny_tree`` fixture, marks its first child as the (hard-coded, not
extractor-derived) "best path", and writes the resulting Graphviz ``.dot``
file. Demonstrates ``DotFileGenerator``'s output format in isolation from
the search algorithm.

Run via: python -m run.ch13.runner_dot_file_generator
"""
from __future__ import annotations

import pathlib

from src.chapters.ch13.factory.jumper.factory_tree_jumper import tiny_tree
from src.chapters.ch13.plotting.dot_file_generator import DotFileGenerator

FILE_NAME = "climb_tiny_mcts.dot"
OUTPUT_DIR = pathlib.Path("pictures/ch13")


def main(show: bool = False) -> str:
    tree = tiny_tree()
    generator = DotFileGenerator.init()
    best_path = [tree.root.children[0]]
    text = generator.generate_dot(tree, best_path)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    out_file = OUTPUT_DIR / FILE_NAME
    generator.write_to_file(str(out_file), text)

    if show:
        print(f"dot -Tpng {out_file} -o {out_file.with_suffix('.png')}")

    return text


if __name__ == "__main__":
    main(show=True)
