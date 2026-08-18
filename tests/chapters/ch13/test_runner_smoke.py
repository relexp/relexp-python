"""Lightweight smoke tests for the (non-animation) ch13 runners.

Java references (C:\\JavaCode\\relexp-java\\src\\run\\java\\ch13\\):
``RunnerSearcherJumper.java``, ``RunnerSearcherLane.java``,
``RunnerDotFileGenerator.java``. (``RunnerSearcherLaneAnimation.java`` is
skipped -- animation is not required per CLAUDE.md and
ch13-analysis.md section 2.)

Per CLAUDE.md ("Runner smoke tests should use small workloads where
practical") and the ch8/ch9/ch10/ch11/ch12 precedent (see
``tests/chapters/ch12/test_runner_smoke.py``), every runner ``main()``
below is assumed to accept small-workload keyword overrides plus a
``show: bool`` flag. Since NO production code exists yet for this chapter
(chapter-converter has not run), every test in this file is EXPECTED to
fail/error until that work lands -- that is normal for python-test-writer
output, not a bug in these tests.

Assumed ``run/ch13/`` module names and ``main()`` signatures are
documented per runner below.
"""
import importlib

import matplotlib

matplotlib.use("Agg")


# ---------------------------------------------------------------------------
# runner_searcher_jumper -- RunnerSearcherJumper.java
# main(max_iterations=100, show=False) -> (tree, path_nodes)
# Small, discrete, readable tree -- Java's own default settings (100
# iterations) are already small enough to use directly, no override
# needed for the smoke test itself.
# ---------------------------------------------------------------------------


def test_runner_searcher_jumper_importable():
    module = importlib.import_module("run.ch13.runner_searcher_jumper")
    assert hasattr(module, "main")


def test_runner_searcher_jumper_runs_and_returns_a_tree_and_best_path():
    module = importlib.import_module("run.ch13.runner_searcher_jumper")
    tree, path_nodes = module.main(max_iterations=100, show=False)
    assert tree.number_of_nodes() > 5
    assert len(path_nodes) > 0


# ---------------------------------------------------------------------------
# runner_searcher_lane -- RunnerSearcherLane.java
# main(max_iterations=1000, show=False) -> (tree, path_nodes, ax_angles, ax_position)
# Java's default is 50,000 iterations (RunnerSettings.laneTest()) -- a
# runner smoke test must NOT run that literally (CLAUDE.md workload
# guidance); a small override keeps this fast while still exercising the
# full search -> extract -> plot pipeline.
# ---------------------------------------------------------------------------


def test_runner_searcher_lane_importable():
    module = importlib.import_module("run.ch13.runner_searcher_lane")
    assert hasattr(module, "main")


def test_runner_searcher_lane_runs_a_small_workload_and_plots_two_charts():
    module = importlib.import_module("run.ch13.runner_searcher_lane")
    tree, path_nodes, ax_angles, ax_position = module.main(max_iterations=1000, show=False)

    assert tree.number_of_nodes() > 0
    assert len(path_nodes) > 0

    assert ax_angles.get_ylabel() == "Angle (Deg)"
    assert ax_angles.get_xlabel() == "Time (ms)"
    series_labels = {line.get_label() for line in ax_angles.lines}
    assert series_labels == {"steer", "heading"}

    assert ax_position.get_ylabel() == "Position (m)"
    assert ax_position.get_xlabel() == "Time (ms)"
    assert len(ax_position.lines) == 1


# ---------------------------------------------------------------------------
# runner_dot_file_generator -- RunnerDotFileGenerator.java
# main(show=False) -> dot_text
# No search at all -- builds FactoryTreeJumper.tiny_tree(), marks the
# first child as the (hard-coded, not extractor-derived) "best path",
# writes the .dot file. Purpose: demonstrate DotFileGenerator's output
# format in isolation, small workload by construction.
# ---------------------------------------------------------------------------


def test_runner_dot_file_generator_importable():
    module = importlib.import_module("run.ch13.runner_dot_file_generator")
    assert hasattr(module, "main")


def test_runner_dot_file_generator_produces_dot_text():
    module = importlib.import_module("run.ch13.runner_dot_file_generator")
    dot_text = module.main(show=False)
    assert dot_text.strip().startswith("digraph")
