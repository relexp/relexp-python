"""Tests for the new shared ``core.gridrl.InformerGridParamsI`` DEFAULT
method behavior.

Java reference: core.gridrl.InformerGridParamsI
(C:\\JavaCode\\relexp-java\\src\\main\\java\\core\\gridrl\\InformerGridParamsI.java)

Java is an interface with several abstract query methods PLUS three
default methods that carry real, meaningful logic:

    default boolean isTerminal(StateGrid state) {
        return isTerminalNonFail(state) || isFail(state);
    }
    default void validateStateAndAction(StateGrid s, ActionGrid a) {
        Preconditions.checkArgument(isValidState(s), ...);
        Preconditions.checkArgument(isValidAction(a), ...);
    }
    default void validateTerminalState(StateGrid state) {
        boolean terminal = isTerminalNonFail(state) || isFail(state);
        Preconditions.checkArgument(terminal, ...);
    }

Because these defaults are reused verbatim by every concrete informer
(chapter 3's InformerSplitting, and future chapters 4-7's informers), the
DESIGN DECISION this test file pins down is: ``InformerGridParamsI``
should be translated as an ``abc.ABC`` with concrete (non-abstract)
methods for ``is_terminal``, ``validate_state_and_action`` and
``validate_terminal_state`` -- NOT a bare ``typing.Protocol`` (which
cannot provide shared default-method implementations to structurally
conforming classes) and NOT reimplemented per chapter (that would
duplicate meaningful logic, which CLAUDE.md's "Core dependencies" section
explicitly forbids: "Do not create chapter-local copies of shared core
functionality"). ch3-analysis.md section 10 flags interface-vs-Protocol
as an open design choice; this test resolves it in favor of an ABC with
concrete defaults, since the alternative (Protocol) cannot express this
requirement at all.

``validate_state_and_action``/``validate_terminal_state`` are expected to
raise ``ValueError`` on violation, consistent with how this codebase
already translates Java ``Preconditions.checkArgument`` failures (see
tests/chapters/ch2/test_function_fitter.py::
test_single_value_read_out_of_declared_range_raises).

A minimal concrete subclass is defined in this test file (not
production code) purely to exercise the shared default behavior in
isolation from any one chapter's environment.
"""
import pytest

from src.core.gridrl.action_grid import ActionGrid
from src.core.gridrl.informer_grid_params import InformerGridParamsI
from src.core.gridrl.state_grid import StateGrid


class _FakeInformer(InformerGridParamsI):
    """Tiny 2x1 informer test double: (0,0) is a normal state, (1,0) is a
    non-fail terminal (goal) state, (2,0) is a fail state. Only N/E are
    valid actions."""

    def environment_name(self) -> str:
        return "Fake"

    def get_pos_x_min_max(self):
        return (0, 2)

    def get_pos_y_min_max(self):
        return (0, 0)

    def get_valid_actions(self):
        return [ActionGrid.N, ActionGrid.E]

    def is_terminal_non_fail(self, state: StateGrid) -> bool:
        return state == StateGrid.of(1, 0)

    def is_fail(self, state: StateGrid) -> bool:
        return state == StateGrid.of(2, 0)

    def is_wall(self, state: StateGrid) -> bool:
        return False

    def is_valid_state(self, state: StateGrid) -> bool:
        return 0 <= state.x <= 2 and state.y == 0

    def is_valid_action(self, action: ActionGrid) -> bool:
        return action in self.get_valid_actions()

    def reward_at_terminal_pos(self, state: StateGrid) -> float:
        return 1.0 if state == StateGrid.of(1, 0) else 0.0

    def reward_move(self) -> float:
        return 0.0

    def xy_min(self):
        return (0, 0)

    def xy_max(self):
        return (2, 0)


@pytest.fixture
def informer():
    return _FakeInformer()


def test_is_terminal_true_for_non_fail_terminal_state(informer):
    assert informer.is_terminal(StateGrid.of(1, 0)) is True


def test_is_terminal_true_for_fail_state(informer):
    assert informer.is_terminal(StateGrid.of(2, 0)) is True


def test_is_terminal_false_for_ordinary_state(informer):
    assert informer.is_terminal(StateGrid.of(0, 0)) is False


def test_validate_state_and_action_passes_silently_for_valid_input(informer):
    informer.validate_state_and_action(StateGrid.of(0, 0), ActionGrid.N)  # must not raise


def test_validate_state_and_action_raises_for_invalid_state(informer):
    with pytest.raises(ValueError):
        informer.validate_state_and_action(StateGrid.of(9, 9), ActionGrid.N)


def test_validate_state_and_action_raises_for_invalid_action(informer):
    with pytest.raises(ValueError):
        informer.validate_state_and_action(StateGrid.of(0, 0), ActionGrid.S)


def test_validate_terminal_state_passes_silently_for_terminal_state(informer):
    informer.validate_terminal_state(StateGrid.of(1, 0))  # must not raise
    informer.validate_terminal_state(StateGrid.of(2, 0))  # must not raise


def test_validate_terminal_state_raises_for_non_terminal_state(informer):
    with pytest.raises(ValueError):
        informer.validate_terminal_state(StateGrid.of(0, 0))
