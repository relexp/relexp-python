"""Tests for chapters.ch12's ``TargetCalculator`` -- Double-DQN-style
target computation. THE MOST IMPORTANT NUMERIC TEST IN THIS CHAPTER
(ch12-analysis.md section 7).

Java reference: chapters.ch12.domain.inv_pendulum.trainer.core.TargetCalculator
(C:\\JavaCode\\relexp-java\\src\\main\\java\\chapters\\ch12\\domain\\inv_pendulum\\trainer\\core\\TargetCalculator.java),
translated from
C:\\JavaCode\\relexp-java\\src\\test\\java\\chapters\\ch12\\TestTargetCalculator.java.

Double-DQN-style target (ch12-analysis.md section 6): for each
experience, ``a_best = agent.choose_action_no_exploration(state_new)``
(action SELECTION via the LIVE network), then
``value_best_action = find_action_value(a_best, agent.read_target_memory(state_new))``
(value EVALUATION via the TARGET network, for that SAME action -- NOT
the target network's own argmax). ``target_value = reward`` if terminal,
else ``reward + discount_factor * value_best_action``.

Ported tests (below the "PORTED" separator) fit the agent's live+target
nets to a constant -50 Q-value everywhere (200 iterations, periodic
live->target sync) as setup, matching Java's TOL=10 (loose, depends on
the underlying NN's fit quality). A NEW isolated test (below the "NEW"
separator, ch12-analysis.md section 7: "no Java test exists for
TargetCalculator's Double-DQN select-live/evaluate-target combination in
isolation") verifies the select-live/evaluate-target formula directly by
deliberately diverging the live and target nets (only the live net is
fit) and checking the exact formula, without depending on either net's
argmax matching the other's.

Assumed module paths: ``src/chapters/ch12/domain/inv_pendulum/trainer/target_calculator.py``
(``TargetCalculator.of(dependencies)``, ``.calculate_targets(mini_batch:
list[ExperiencePendulum]) -> list[ActionAndItsValue]``),
``src/chapters/ch12/domain/inv_pendulum/trainer/trainer_dependencies_pendulum.py``
(``.agent``, ``.environment``, ``.trainer_parameters``,
``.episodes_between_target_updates``,
``.mini_batch_dependant_learning_rate(episode_index)``).
"""
import pytest

from src.chapters.ch12.domain.inv_pendulum.agent.action_and_its_value import find_action_value
from src.chapters.ch12.domain.inv_pendulum.environment.action_pendulum import ActionPendulum
from src.chapters.ch12.domain.inv_pendulum.environment.start_state_suppliers import (
    StartStateSupplierEnum,
)
from src.chapters.ch12.domain.inv_pendulum.environment.state_pendulum import StatePendulum
from src.chapters.ch12.domain.inv_pendulum.environment.step_return_pendulum import StepReturnPendulum
from src.chapters.ch12.domain.inv_pendulum.trainer.experience_pendulum import ExperiencePendulum
from src.chapters.ch12.domain.inv_pendulum.trainer.target_calculator import TargetCalculator
from src.chapters.ch12.factory.mocked_train_data_factory import (
    get_action_value_list_with_value,
    get_list_of_random_inputs,
)
from src.chapters.ch12.factory.trainer_dependencies_factory import create_for_test

N_ITER = 200
BATCH_SIZE = 10
VALUE = -50.0
TOL = 10.0
DUMMY_EI = 0

REWARD = 100.0
STATE0 = StatePendulum.of_start(VALUE, VALUE)
STATE1 = StatePendulum.of_start(1.0, 1.0)

STEP_RETURN_NOT_TERM = StepReturnPendulum(state_new=STATE1, is_fail=False, is_terminal=False, reward=REWARD)
STEP_RETURN_TERM = StepReturnPendulum(state_new=STATE1, is_fail=False, is_terminal=True, reward=REWARD)

EXPER_NOT_TERM = ExperiencePendulum.of(STATE0, ActionPendulum.N, STEP_RETURN_NOT_TERM)
EXPER_TERM = ExperiencePendulum.of(STATE0, ActionPendulum.N, STEP_RETURN_TERM)


@pytest.fixture
def dependencies():
    return create_for_test()


def _fit_agent_memory_to_constant(dependencies):
    agent = dependencies.agent
    pendulum_parameters = dependencies.environment.parameters
    for i in range(N_ITER):
        rows = get_list_of_random_inputs(BATCH_SIZE, pendulum_parameters)
        av_list = get_action_value_list_with_value(rows, VALUE)
        state_list = StatePendulum.get_state_pendulum_list(rows)
        agent.fit(state_list, av_list, dependencies.mini_batch_dependant_learning_rate(DUMMY_EI))
        if i % dependencies.episodes_between_target_updates == DUMMY_EI:
            agent.copy_params_to_target_net()


@pytest.fixture
def target_calculator(dependencies):
    _fit_agent_memory_to_constant(dependencies)
    return TargetCalculator.of(dependencies)


# ---------------------------------------------------------------------------
# PORTED from TestTargetCalculator.java
# ---------------------------------------------------------------------------


def test_state_00_reads_back_the_fitted_constant_value(dependencies, target_calculator):
    start_state = StartStateSupplierEnum.ZERO_ANGLE_ZERO_SPEED.create().get_start_state()
    av_list = dependencies.agent.read(start_state)
    for av in av_list:
        assert av.action_value == pytest.approx(VALUE, abs=TOL)


def test_not_terminal_bootstraps_reward_plus_discounted_value(dependencies, target_calculator):
    av_list = target_calculator.calculate_targets([EXPER_NOT_TERM])
    df = dependencies.trainer_parameters.discount_factor
    assert av_list[0].action_value == pytest.approx(REWARD + df * VALUE, abs=TOL)


def test_terminal_drops_the_bootstrap_term_entirely(dependencies, target_calculator):
    av_list = target_calculator.calculate_targets([EXPER_TERM])
    assert av_list[0].action_value == pytest.approx(REWARD, abs=TOL)


# ---------------------------------------------------------------------------
# NEW -- isolated select-live/evaluate-target formula check
# ---------------------------------------------------------------------------


def test_double_dqn_selects_with_live_net_but_evaluates_with_target_net():
    """Deliberately diverge live and target nets (only live is fit, target
    stays at its post-construction, live-synced-once snapshot) and check
    the target-calculation formula exactly: the bootstrap value must be
    the TARGET net's reading for the LIVE net's best action -- not the
    target net's own argmax, and not the live net's own value for that
    action."""
    dependencies = create_for_test()
    agent = dependencies.agent
    probe_state = StatePendulum.of_start(0.5, 0.5)

    # Push the live net's CW output at probe_state far above N/CCW, many
    # iterations, so choose_action_no_exploration(probe_state) reliably
    # returns CW. copy_params_to_target_net() is deliberately never
    # called here, so the target net stays at its (near-initial) synced
    # snapshot from AgentPendulum.of() while only the live net moves.
    from src.chapters.ch12.domain.inv_pendulum.agent.action_and_its_value import ActionAndItsValue

    for _ in range(300):
        agent.fit([probe_state], [ActionAndItsValue.of(ActionPendulum.CW, 1000.0)],
                   dependencies.trainer_parameters.learning_rate_start_end[0])

    live_best = agent.choose_action_no_exploration(probe_state)
    assert live_best == ActionPendulum.CW

    experience = ExperiencePendulum.of(
        STATE0, ActionPendulum.N,
        StepReturnPendulum(state_new=probe_state, is_fail=False, is_terminal=False, reward=REWARD))

    target_calculator = TargetCalculator.of(dependencies)
    actual = target_calculator.calculate_targets([experience])[0].action_value

    target_reading_for_live_best = find_action_value(live_best, agent.read_target_memory(probe_state)).action_value
    df = dependencies.trainer_parameters.discount_factor
    expected = REWARD + df * target_reading_for_live_best

    assert actual == pytest.approx(expected, abs=1e-6)
