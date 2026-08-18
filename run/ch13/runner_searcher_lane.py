"""Runs MCTS on the continuous-state lane-change scenario, writes a
depth-limited Graphviz ``.dot`` file of the tree (the full search still
runs at ``max_iterations``, only the exported graph is depth-capped for
readability), then plots the optimal path's steering/heading angles and
lateral (y) position against a synthetic time-in-milliseconds axis
(``index * time_step * 1000``, not each node's own recorded state time).

Run via: python -m run.ch13.runner_searcher_lane
"""
from __future__ import annotations

import dataclasses
import math
import pathlib
import time

import matplotlib.pyplot as plt

from src.chapters.ch13.domain.searcher.optimal_path_extractor import OptimalPathExtractor
from src.chapters.ch13.domain.searcher.searcher import Searcher
from src.chapters.ch13.factory.lane_change.factory_dependencies_lane_change import runner as dependencies_runner
from src.chapters.ch13.factory.lane_change.factory_tree_lane_change import only_root
from src.chapters.ch13.plotting.dot_file_generator import DotFileGenerator

MAX_DEPTH_IN_PLOT = 2
OUTPUT_DIR = pathlib.Path("pictures/ch13")


def _plot_angles(x_list: list[float], angle_steer: list[float], angle_head: list[float]):
    _, ax = plt.subplots()
    ax.plot(x_list, angle_steer, label="steer")
    ax.plot(x_list, angle_head, label="heading")
    ax.set_xlabel("Time (ms)")
    ax.set_ylabel("Angle (Deg)")
    ax.legend(loc="lower right")
    return ax


def _plot_position(x_list: list[float], y_pos: list[float]):
    _, ax = plt.subplots()
    ax.plot(x_list, y_pos, label="y")
    ax.set_xlabel("Time (ms)")
    ax.set_ylabel("Position (m)")
    return ax


def main(max_iterations: int = 50_000, show: bool = False):
    dependencies = dependencies_runner()
    dependencies = dataclasses.replace(
        dependencies,
        searcher_settings=dataclasses.replace(dependencies.searcher_settings, max_iterations=max_iterations),
    )
    searcher = Searcher.of(dependencies)
    root = only_root()

    start = time.perf_counter()
    tree = searcher.search(root)
    print(f"Time (s): {time.perf_counter() - start:.2f}")

    path_extractor = OptimalPathExtractor.of(dependencies)
    path_nodes = path_extractor.extract(root).nodes

    generator = DotFileGenerator.init(MAX_DEPTH_IN_PLOT)
    text = generator.generate_dot(tree, path_nodes)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    generator.write_to_file(str(OUTPUT_DIR / "lane_runner_mcts.dot"), text)

    actions = [node.action() for node in path_nodes]
    angle_steer = [math.degrees(action.steering_angle) for action in actions]
    angle_head = [math.degrees(node.state().heading_angle) for node in path_nodes]
    y_pos = [node.state().y for node in path_nodes]
    time_step_s = dependencies.environment.parameters.time_step
    x_list = [i * time_step_s * 1000 for i in range(len(path_nodes))]

    ax_angles = _plot_angles(x_list, angle_steer, angle_head)
    ax_position = _plot_position(x_list, y_pos)

    if show:
        plt.show()

    return tree, path_nodes, ax_angles, ax_position


if __name__ == "__main__":
    main(show=True)
