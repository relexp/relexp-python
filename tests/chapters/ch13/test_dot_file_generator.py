"""NEW tests for chapters.ch13's ``DotFileGenerator`` -- a Graphviz
``.dot`` text export of the search tree (diagnostic visualization of tree
shape/value landscape, not a data-series chart).

Java reference: ``chapters.ch13.plotting.DotFileGenerator``
(C:\\JavaCode\\relexp-java\\src\\main\\java\\chapters\\ch13\\plotting\\DotFileGenerator.java).
Per ``claude/translation/ch13-analysis.md`` sections 7/8/10, no Java test
asserts on the generated `.dot` text content (only that runners/tests
successfully write a file without throwing) -- there is no byte-for-byte
ground truth to match. These are NEW tests asserting the semantically
important properties CLAUDE.md/the analysis call out: every node appears,
edges belonging to the supplied best path are drawn THICK (penwidth 3)
and all others THIN (penwidth 1), and a depth cutoff prunes the traversal.
Exact formatting/labels are intentionally not pinned down 1:1 with Java's
``String.format`` patterns.

Assumed API: ``DotFileGenerator.init(max_depth=None) -> DotFileGenerator``
(unlimited depth when omitted, matching Java's ``init()`` no-arg overload
defaulting to ``Integer.MAX_VALUE``), ``generator.generate_dot(tree,
best_path=None) -> str``, ``generator.write_to_file(file_path, dot_text)
-> None`` (module ``src/chapters/ch13/plotting/dot_file_generator.py``).
"""
from src.chapters.ch13.factory.jumper.factory_tree_jumper import tiny_tree
from src.chapters.ch13.plotting.dot_file_generator import DotFileGenerator


def test_generate_dot_is_a_well_formed_digraph_containing_every_node_name():
    tree = tiny_tree()
    generator = DotFileGenerator.init()
    text = generator.generate_dot(tree)

    assert text.strip().startswith("digraph")
    assert text.strip().endswith("}")
    for node in (tree.root, *tree.root.children):
        assert node.name in text


def test_best_path_edges_are_thick_and_other_edges_are_thin():
    tree = tiny_tree()
    child0, child1 = tree.root.children
    generator = DotFileGenerator.init()
    text = generator.generate_dot(tree, best_path=[child0])

    lines = text.splitlines()
    edge_to_child0 = next(line for line in lines if f"{tree.root.name}" in line and f"{child0.name}" in line)
    edge_to_child1 = next(line for line in lines if f"{tree.root.name}" in line and f"{child1.name}" in line)

    assert "penwidth=3" in edge_to_child0  # thick penwidth for the best-path edge
    assert "penwidth=3" not in edge_to_child1  # thin penwidth for the non-best-path edge


def test_generate_dot_with_no_best_path_draws_all_edges_thin():
    tree = tiny_tree()
    generator = DotFileGenerator.init()
    text = generator.generate_dot(tree, best_path=None)

    # No edge should carry the thick (3) penwidth when no best path is given.
    edge_lines = [line for line in text.splitlines() if "->" in line]
    assert edge_lines  # sanity: the tiny tree does have edges
    assert not any("penwidth=3" in line for line in edge_lines)


def test_max_depth_cutoff_excludes_deeper_nodes():
    """max_depth=0 means only the root itself is traversed -- neither
    child (both at depth 1) should appear in the output."""
    tree = tiny_tree()
    child0, child1 = tree.root.children
    generator = DotFileGenerator.init(max_depth=0)
    text = generator.generate_dot(tree)

    assert tree.root.name in text
    assert child0.name not in text
    assert child1.name not in text


def test_write_to_file_writes_the_dot_text(tmp_path):
    tree = tiny_tree()
    generator = DotFileGenerator.init()
    text = generator.generate_dot(tree)

    out_file = tmp_path / "tiny_tree.dot"
    generator.write_to_file(str(out_file), text)

    assert out_file.read_text() == text
