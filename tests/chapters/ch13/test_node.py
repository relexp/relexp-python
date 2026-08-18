"""Tests for chapters.ch13's ``Node`` -- a single decision point in the MCTS
search tree.

Java references: ``chapters.ch13.domain.tree.Node`` / ``NodeInfo`` /
``Family`` / ``Statistics``
(C:\\JavaCode\\relexp-java\\src\\main\\java\\chapters\\ch13\\domain\\tree\\).
Per ``claude/translation/ch13-analysis.md`` sections 2 and 9/10, the Java
3-way ``Node``/``NodeInfo``/``Family`` split is a Java encapsulation idiom
with no behavior worth preserving 1:1 -- the Python port folds all three
into a single ``Node`` class (``CLAUDE.md``'s anti-boilerplate guidance).
``Statistics`` (count, running-mean value) stays a small separate class
per section 9's suggested file layout.

Assumed API (module ``src/chapters/ch13/domain/tree/node.py``), following
this repo's established convention of keeping DERIVED/computed accessors
as Java-mirroring methods-with-parens (see
``src/chapters/ch12/domain/inv_pendulum/trainer/experience_pendulum.py``'s
``.reward()``/``.is_terminal()``/``.state_new()``) while STORED fields stay
plain attributes:

    class Node(Generic[S, A]):
        name: str                        # stored
        experience: Experience[S, A]      # stored
        parent: Node | None                # stored
        children: list[Node]               # stored
        actions_available: list[A]         # stored
        statistics: Statistics             # stored (count, value)

        @staticmethod
        def of(name, parent, experience, actions_available) -> Node: ...

        def state(self) -> S                     # experience.state_new
        def action(self) -> A                     # experience.action
        def reward(self) -> float                 # experience.reward
        def is_terminal(self) -> bool              # experience.is_terminal
        def is_fail(self) -> bool                  # experience.is_fail
        def is_root(self) -> bool                  # parent is None
        def value(self) -> float                   # statistics.value
        def count(self) -> int                     # statistics.count
        def is_all_actions_tried(self) -> bool      # len(children) == len(actions_available)
        def is_leaf(self) -> bool                   # not is_all_actions_tried()
        def is_expandable(self) -> bool             # not is_terminal()
        def is_simulate(self) -> bool               # not is_terminal()
        def tried_actions(self) -> list[A]
        def non_tried_actions(self) -> list[A]
        def is_child_present(self, action) -> bool
        def value_child(self, action) -> float
        def child_for_action(self, action) -> Node | None
        def add_child(self, child) -> None
        def update(self, learning_rate, single_return) -> None

Fixture mirrors Java's ``TestNode`` setup exactly: a jumper root
(``StateJumper.zero_height()``) with two hand-built children reached by
``up`` and ``n``.

Note: ``StateJumper`` itself is assumed to be a plain frozen dataclass with
STORED ``height``/``x_pos`` int fields (accessed as plain attributes, e.g.
``state.height``, no parens) -- Java's ``height()``/``x()`` getter methods
are simple field wrappers around package-private fields, not derived
values, so per ``CLAUDE.md``'s "avoid unnecessary getters" they are not
mirrored as Python methods here.
"""
import pytest

from src.chapters.ch13.domain.environment.experience import Experience
from src.chapters.ch13.domain.tree.node import Node
from src.chapters.ch13.factory.jumper.jumper_parameters_factory import produce
from src.chapters.ch13.implem.jumper.action_jumper import ActionJumper
from src.chapters.ch13.implem.jumper.environment_jumper import EnvironmentJumper
from src.chapters.ch13.implem.jumper.state_jumper import StateJumper

TOL = 0.0001
LEARNING_RATE = 1.0


@pytest.fixture
def nodes():
    root = Node.of("root", None, Experience.no_term(None, None, 0.0, StateJumper.zero_height()),
                    ActionJumper.actions())
    environment = EnvironmentJumper.of(produce())
    state = root.state()
    action_up = ActionJumper.UP
    action_down = ActionJumper.N
    exp_up = Experience.of(state, action_up, environment.step(state, action_up))
    exp_down = Experience.of(state, action_down, environment.step(state, action_down))
    node_child_up = Node.of("chUp", root, exp_up, ActionJumper.actions())
    node_child_down = Node.of("chDown", root, exp_down, ActionJumper.actions())
    return root, node_child_up, node_child_down


def test_constructor(nodes):
    root, _, _ = nodes
    assert root.name is not None
    assert root.state() is not None
    assert root.action() is None
    assert root.parent is None
    assert root.is_root() is True
    assert root.children is not None


def test_update_sets_count_and_value_from_a_single_return(nodes):
    root, _, _ = nodes
    root.update(LEARNING_RATE, 10.0)
    assert root.value() == pytest.approx(10.0, abs=TOL)
    assert root.count() == 1


def test_update_twice_with_same_return_gives_plain_arithmetic_mean(nodes):
    root, _, _ = nodes
    single_return = 10.0
    root.update(LEARNING_RATE, single_return)
    root.update(LEARNING_RATE, single_return)
    mean = (single_return + single_return) / 2.0
    assert root.value() == pytest.approx(mean, abs=TOL)
    assert root.count() == 2


def test_add_child_updates_root_child_bookkeeping_without_touching_root_stats(nodes):
    root, node_child_up, _ = nodes
    root.add_child(node_child_up)

    assert len(root.children) == 1
    assert root.is_all_actions_tried() is False
    assert root.is_leaf() is True
    assert root.count() == 0
    assert root.value() == pytest.approx(0.0, abs=TOL)
    assert root.reward() == pytest.approx(0.0, abs=TOL)
    assert root.is_child_present(ActionJumper.UP) is True
    assert root.is_child_present(ActionJumper.N) is False
    assert root.value_child(ActionJumper.UP) == pytest.approx(0.0, abs=TOL)
    assert root.non_tried_actions() == [ActionJumper.N]


def test_add_two_children_makes_root_fully_expanded(nodes):
    root, node_child_up, node_child_down = nodes
    root.add_child(node_child_up)
    root.add_child(node_child_down)

    assert len(root.children) == 2
    assert root.is_all_actions_tried() is True
    assert root.is_leaf() is False
    assert root.non_tried_actions() == []


def test_child_for_action_finds_the_matching_child(nodes):
    root, node_child_up, node_child_down = nodes
    root.add_child(node_child_up)
    root.add_child(node_child_down)

    assert root.child_for_action(ActionJumper.UP) == node_child_up
    assert root.child_for_action(ActionJumper.N) == node_child_down


def test_node_state_is_the_post_transition_state_not_the_pre_transition_state(nodes):
    """RL-correctness guard (ch13-analysis.md section 6): a tree node's
    ``state()`` must read ``experience.state_new``, i.e. the state you
    would be IN after taking the node's action -- never the state the
    action was taken FROM."""
    root, node_child_up, _ = nodes
    assert node_child_up.state() != root.state()
    assert node_child_up.state().height == 1
    assert node_child_up.action() == ActionJumper.UP
