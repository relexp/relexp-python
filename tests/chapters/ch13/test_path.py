"""Tests for chapters.ch13's ``Path`` (folds Java's ``Path``+``PathInfo``,
see ``claude/translation/ch13-analysis.md`` section 9).

Java references: ``chapters.ch13.domain.searcher.path.Path`` /
``PathInfo``
(C:\\JavaCode\\relexp-java\\src\\main\\java\\chapters\\ch13\\domain\\searcher\\path\\).

THE SINGLE MOST IMPORTANT TEST IN THIS CHAPTER is
``test_returns_uses_absolute_position_discounting_not_position_relative``
below. ``PathInfo.returns(discount)`` (what ``BackPropagator`` actually
uses to update every tree node's value) discounts each reward by
``discount ** i`` using the ABSOLUTE index ``i`` within the combined
tree+simulation reward list, then takes a reverse/suffix cumulative sum.
``PathInfo.returnForPosInPath(pos, discount)`` is a DIFFERENT, correctly
POSITION-RELATIVE computation (textbook discounted return from position
``pos``). At ``discount == 1.0`` the two formulas are indistinguishable
(``1**i == 1`` for all ``i``) -- this is why NO existing Java test at a
non-1.0 discount catches a regression that "simplifies" ``returns()`` to
be position-relative (matching the more intuitive ``returnForPosInPath``
formula). A python-fixer (or a careless chapter-converter) that makes this
"simplification" MUST fail the test below.

Assumed API (module ``src/chapters/ch13/domain/searcher/path.py``):
``Path.init() -> Path`` (both lists empty), ``Path.of(nodes, simulation)
-> Path``, ``path.add_node(node)``, ``path.add_experience(exp)``,
``path.reset()``, ``path.length() -> int``,
``path.length_nodes_tree() -> int``, ``path.length_nodes_simulation() ->
int``, ``path.rewards_tree() -> list[float]``,
``path.rewards_simulation() -> list[float]``,
``path.rewards_tree_and_simulation() -> list[float]``,
``path.returns(discount) -> list[float]``,
``path.return_for_pos_in_path(pos, discount) -> float``,
``path.is_any_fail() -> bool``, ``path.is_any_terminal_in_tree() -> bool``,
``path.is_any_terminal_in_simulation() -> bool``,
``path.values_tree() -> list[float]``.

Also assumes ``Experience`` (module
``src/chapters/ch13/domain/environment/experience.py``) is a plain
dataclass with STORED fields in this exact order --
``Experience(state, action, reward, state_new, is_terminal, is_fail)``
(matching the Java record field order), constructible either positionally
(used below for hand-built dummy fixtures) or via
``Experience.of(state, action, step_return)`` / ``Experience.no_term(state,
action, reward, state_new)`` (``is_terminal=False, is_fail=False``).
"""
import pytest

from src.chapters.ch13.domain.environment.experience import Experience
from src.chapters.ch13.domain.searcher.path import Path
from src.chapters.ch13.domain.tree.node import Node
from src.chapters.ch13.factory.jumper.factory_tree_jumper import tiny_tree
from src.chapters.ch13.factory.jumper.jumper_parameters_factory import produce
from src.chapters.ch13.implem.jumper.action_jumper import ActionJumper
from src.chapters.ch13.implem.jumper.environment_jumper import EnvironmentJumper

ACTION = ActionJumper.UP
DISCOUNT_UNITY = 1.0


@pytest.fixture
def jumper_path():
    """(root) -> (newNode) -> (simExp0) -> (simExp1), mirrors Java's
    TestPath fixture exactly."""
    tree = tiny_tree()
    new_node = tree.root.children[0]
    tree_nodes = [tree.root, new_node]

    environment = EnvironmentJumper.of(produce())
    simulation = []
    step_return_0 = environment.step(new_node.state(), ACTION)
    simulation.append(Experience.of(new_node.state(), ACTION, step_return_0))
    step_return_1 = environment.step(step_return_0.state_new, ACTION)
    simulation.append(Experience.of(step_return_0.state_new, ACTION, step_return_1))
    return Path.of(tree_nodes, simulation)


def test_correct_path(jumper_path):
    assert jumper_path.length() == 4
    assert jumper_path.length_nodes_simulation() == 2
    assert len(jumper_path.rewards_tree_and_simulation()) == 4
    assert jumper_path.return_for_pos_in_path(0, DISCOUNT_UNITY) == pytest.approx(3.0)
    assert jumper_path.is_any_terminal_in_tree() is False
    assert jumper_path.is_any_terminal_in_simulation() is True


# ---------------------------------------------------------------------------
# THE critical numerical-correctness test: returns() (absolute-position
# discounting, production) vs. return_for_pos_in_path() (position-relative
# discounting, textbook/test-only) must give DIFFERENT numbers at any
# position beyond 0, for any discount != 1.0.
#
# Hand-built path: 3 tree nodes with rewards [2.0, 3.0, 4.0], no
# simulation component, discount = 0.5. Deliberately independent of the
# jumper/lane_change environments -- pure dummy states/actions -- so this
# test exercises PathInfo's formula in isolation.
#
# By hand:
#   discounted_elements([2, 3, 4], 0.5) = [2*0.5**0, 3*0.5**1, 4*0.5**2]
#                                        = [2.0, 1.5, 1.0]
#   returns (suffix cumulative sum)     = [2.0+1.5+1.0, 1.5+1.0, 1.0]
#                                        = [4.5, 2.5, 1.0]
#
#   return_for_pos_in_path(0, 0.5) = sum([2*1, 3*0.5, 4*0.25])       = 4.5
#   return_for_pos_in_path(1, 0.5) = sum([3*1, 4*0.5])               = 5.0
#   return_for_pos_in_path(2, 0.5) = sum([4*1])                      = 4.0
#
# At position 0 the two formulas necessarily agree (discount**0 == 1 for
# either indexing convention). At position 1 and 2 they MUST diverge:
#   returns()[1] == 2.5   vs.   return_for_pos_in_path(1, 0.5) == 5.0
#   returns()[2] == 1.0   vs.   return_for_pos_in_path(2, 0.5) == 4.0
# and the exact relationship is returns()[i] == discount**i *
# return_for_pos_in_path(i, discount) -- the extra discount**i factor
# ch13-analysis.md section 6 flags as the safety-critical detail.
# ---------------------------------------------------------------------------


def _make_hand_built_path():
    root = Node.of("n0", None, Experience.no_term("s0", None, 2.0, "s0"), [])
    node1 = Node.of("n1", root, Experience("s0", "a", 3.0, "s1", False, False), [])
    node2 = Node.of("n2", node1, Experience("s1", "a", 4.0, "s2", False, False), [])
    return Path.of([root, node1, node2], [])


def test_returns_uses_absolute_position_discounting_not_position_relative():
    path = _make_hand_built_path()
    discount = 0.5

    returns = path.returns(discount)
    assert returns == pytest.approx([4.5, 2.5, 1.0])

    return_pos_0 = path.return_for_pos_in_path(0, discount)
    return_pos_1 = path.return_for_pos_in_path(1, discount)
    return_pos_2 = path.return_for_pos_in_path(2, discount)

    assert return_pos_0 == pytest.approx(4.5)
    assert return_pos_1 == pytest.approx(5.0)
    assert return_pos_2 == pytest.approx(4.0)

    # Position 0 necessarily agrees (discount**0 == 1 either way)...
    assert returns[0] == pytest.approx(return_pos_0)

    # ...but positions 1 and 2 MUST differ. A "simplified" returns()
    # that is secretly position-relative would make these equal --
    # that is exactly the regression this test exists to catch.
    assert returns[1] != pytest.approx(return_pos_1)
    assert returns[2] != pytest.approx(return_pos_2)

    # And the precise relationship must hold: returns()[i] == discount**i
    # * return_for_pos_in_path(i, discount).
    assert returns[1] == pytest.approx(discount**1 * return_pos_1)
    assert returns[2] == pytest.approx(discount**2 * return_pos_2)


def test_returns_and_return_for_pos_agree_when_discount_is_one():
    """At discount=1.0 (every shipped 'normal' backup regime) the extra
    discount**i factor is invisible (1**i == 1), so the two formulas
    coincide at every position -- this is exactly why no discount=1.0
    test can distinguish them, and why this chapter needed a dedicated
    non-1.0 test above."""
    path = _make_hand_built_path()
    returns = path.returns(1.0)
    for i in range(3):
        assert returns[i] == pytest.approx(path.return_for_pos_in_path(i, 1.0))


def test_returns_matches_reward_list_utils_composition():
    """returns(discount) must be exactly
    get_returns(discounted_elements(rewards_tree_and_simulation(), discount))
    -- ch13-analysis.md section 4/6: PathInfo.returns builds directly on
    top of the new core.learningutils.reward_list_utils helpers."""
    from src.core.learningutils.reward_list_utils import discounted_elements, get_returns

    path = _make_hand_built_path()
    discount = 0.5
    expected = get_returns(discounted_elements(path.rewards_tree_and_simulation(), discount))
    assert path.returns(discount) == pytest.approx(expected)


# ---------------------------------------------------------------------------
# Smaller behavioral tests.
# ---------------------------------------------------------------------------


def test_is_any_fail_true_when_a_simulation_experience_fails():
    root = Node.of("n0", None, Experience.no_term("s0", None, 0.0, "s0"), [])
    fail_exp = Experience("s0", "a", -10.0, "s1", True, True)
    path = Path.of([root], [fail_exp])
    assert path.is_any_fail() is True


def test_is_any_fail_false_when_nothing_fails():
    root = Node.of("n0", None, Experience.no_term("s0", None, 0.0, "s0"), [])
    ok_exp = Experience("s0", "a", 1.0, "s1", False, False)
    path = Path.of([root], [ok_exp])
    assert path.is_any_fail() is False


def test_values_tree_reflects_current_node_values_before_and_after_update():
    path = _make_hand_built_path()
    assert path.values_tree() == pytest.approx([0.0, 0.0, 0.0])

    path.nodes[0].update(1.0, 5.0)
    assert path.values_tree() == pytest.approx([5.0, 0.0, 0.0])


def test_reset_clears_both_node_and_simulation_lists():
    """ch13-analysis.md section 6: the SAME Path object is reused every
    MCTS iteration, explicitly reset() at the start of each one -- this
    must clear both lists, not just one."""
    path = _make_hand_built_path()
    assert path.length_nodes_tree() == 3
    path.reset()
    assert path.length_nodes_tree() == 0
    assert path.length_nodes_simulation() == 0
    assert path.length() == 0


def test_init_then_add_node_builds_up_a_path_incrementally():
    path = Path.init()
    assert path.length() == 0
    root = Node.of("n0", None, Experience.no_term("s0", None, 0.0, "s0"), [])
    path.add_node(root)
    assert path.length_nodes_tree() == 1
    exp = Experience("s0", "a", 1.0, "s1", False, False)
    path.add_experience(exp)
    assert path.length_nodes_simulation() == 1
    assert path.length() == 2
