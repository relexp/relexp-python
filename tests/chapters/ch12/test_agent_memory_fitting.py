"""Tests for chapters.ch12's ``AgentMemory`` -- the low-level neural
Q-value network wrapper, tested directly (below ``AgentPendulum``).

Java reference: chapters.ch12.domain.inv_pendulum.agent.memory.AgentMemory
(C:\\JavaCode\\relexp-java\\src\\main\\java\\chapters\\ch12\\domain\\inv_pendulum\\agent\\memory\\AgentMemory.java),
translated from
C:\\JavaCode\\relexp-java\\src\\test\\java\\chapters\\ch12\\TestAgentMemoryFitting.java.

200 fit iterations against ``MockedTrainDataFactory``'s 8-row dataset
(``get_action_value_list``, POSITIVE 10.0 values: angle<0 -> CW=10,
angle>0 -> CCW=10, ~(0,0) -> N=10), TOL=2. Mirrors the "start from the
frozen target memory's own predictions, only overwrite the taken action's
column" fit-target construction rule (ch12-analysis.md section 6,
identical in spirit to the bandit trainer's
``getTargetBatchStartingFromPredictionsToNotAffectNonAppliedActions``):
``memory_tar`` is copied from a fresh ``memory`` ONCE and never fit again,
so every iteration's non-taken-action target columns come from that same
frozen (near-initial, near-zero-ish) network -- this is why the OTHER two
action columns stay close to 0 (TOL=2) even though only the taken
action's column is ever pushed toward 10.

``ActionPendulum.get_all_actions()`` order (CCW, N, CW) is load-bearing
(ch12-analysis.md section 2): it is how a 3-output network's columns map
to actions. ``action_index(action)`` below resolves an action to its
column index via that fixed ordering, standing in for Java's
``action.ordinal()``.

Assumed module paths: ``src/chapters/ch12/domain/inv_pendulum/agent/agent_memory_pendulum.py``
(``AgentMemory.of(agent_parameters, trainer_parameters)``, ``.predict(inputs:
list[list[float]]) -> list[list[float]]``, ``.fit(inputs, targets, lr)``,
``.copy(other)``, ``.model`` attribute -- the wrapped
``core.nextlevelrl.neural.dense_network.DenseNetwork``, mirroring Java's
``getModel()``).
"""
import pytest

from src.chapters.ch12.domain.inv_pendulum.agent.agent_memory_pendulum import AgentMemory
from src.chapters.ch12.domain.inv_pendulum.environment.action_pendulum import ActionPendulum
from src.chapters.ch12.factory.agent_parameters_factory import create_for_test as agent_params_for_test
from src.chapters.ch12.factory.mocked_train_data_factory import get_action_value_list, get_list_of_inputs
from src.chapters.ch12.factory.trainer_parameters_factory import create_for_test as trainer_params_for_test

N_ITER = 200
TOL = 2.0
LR = 0.01


def action_index(action: ActionPendulum) -> int:
    return ActionPendulum.get_all_actions().index(action)


def _create_out_data(memory_tar: AgentMemory, inputs: list[list[float]], av_list) -> list[list[float]]:
    target_predictions = [list(row) for row in memory_tar.predict(inputs)]
    for i, av in enumerate(av_list):
        target_predictions[i][action_index(av.action)] = av.action_value
    return target_predictions


@pytest.fixture(scope="module")
def agent_parameters():
    return agent_params_for_test()


@pytest.fixture(scope="module")
def memory(agent_parameters):
    trainer_parameters = trainer_params_for_test()
    memory = AgentMemory.of(agent_parameters, trainer_parameters)
    memory_tar = AgentMemory.of(agent_parameters, trainer_parameters)
    memory_tar.copy(memory)

    rows = get_list_of_inputs()
    for _ in range(N_ITER):
        av_list = get_action_value_list(rows)
        out_data = _create_out_data(memory_tar, rows, av_list)
        memory.fit(rows, out_data, LR)
    return memory


def test_memory_and_its_model_are_created(memory):
    assert memory is not None
    assert memory.model is not None


def _assert_input_gives_output(memory, agent_parameters, in_row, idx_out, expected):
    output = memory.predict([in_row])[0]
    other_idx = [i for i in range(3) if i != idx_out]

    assert output is not None
    assert len(output) == agent_parameters.n_outputs
    assert output[idx_out] == pytest.approx(expected, abs=TOL)
    assert output[other_idx[0]] == pytest.approx(0.0, abs=TOL)
    assert output[other_idx[1]] == pytest.approx(0.0, abs=TOL)


def test_zero_angle_zero_speed_fits_n_to_ten(memory, agent_parameters):
    _assert_input_gives_output(memory, agent_parameters, [0.0, 0.0], action_index(ActionPendulum.N), 10)


def test_positive_angle_fits_ccw_to_ten(memory, agent_parameters):
    _assert_input_gives_output(memory, agent_parameters, [1.0, 0.0], action_index(ActionPendulum.CCW), 10)


def test_negative_angle_fits_cw_to_ten(memory, agent_parameters):
    _assert_input_gives_output(memory, agent_parameters, [-1.0, 0.0], action_index(ActionPendulum.CW), 10)
