"""Tests for ``domain.trainers.during_episode.MultiStepMemoryUpdater``.

Java reference: chapters.ch6.domain.trainers.during_episode.MultiStepMemoryUpdater
(C:\\JavaCode\\relexp-java\\src\\main\\java\\chapters\\ch6\\domain\\trainers\\during_episode\\MultiStepMemoryUpdater.java)
Java test: TestMultiStepMemoryUpdater.java

THIS IS THE CHAPTER'S MOST IMPORTANT CORRECTNESS PIN (ch6-analysis.md
sections 6/10): the only place in the whole chapter's Java test suite
that exercises ``gamma != 1`` -- everywhere else (every other test, every
runner/factory) hardcodes ``gamma=1``, under which the n-step-Sarsa
asymmetry between ``ReturnCalculator`` (explicit ``gamma**(stepFutureExp -
tau)`` on the bootstrap term) and the agents' own ``calculate_value_target``
(NO explicit gamma power on the bootstrap, since it relies entirely on
sum_rewards' already-windowed discounting) is numerically invisible. Ported
LITERALLY, including the exact ``gamma=0.5`` cases -- these are EXACT-VALUE
assertions (not tolerance-based) on ``learning_rate=1.0`` (a full
Bellman-style overwrite each update, no partial blending). Do not widen
these values or "fix" the underlying formula to be gamma-consistent
between the two code paths -- that would diverge from Java's actual
behavior for any future ``gamma != 1`` configuration.

Java pseudocode (``MultiStepMemoryUpdater.updateAgentMemory``):

    sumOfRewards = ReturnCalculator.calculateReturnAtTau(tau, experiences)
    (s, a) = experiences[tau].(state, action)
    saValue = agent.read(StateActionGrid(s, a))
    valueTar = saValue + learningRate * (sumOfRewards - saValue)
    agent.getMemory().write(StateActionGrid(s, a), valueTar)   # <-- DIRECT memory write,
                                                                 #     bypasses agent.fit()
                                                                 #     and its td_max clipping
                                                                 #     entirely (see the
                                                                 #     dedicated bypass test
                                                                 #     below)

``ReturnCalculator.calculateReturnAtTau`` (used internally):

    stepFutureExp = tau + backupHorizon
    G = sum_{k=tau}^{min(stepFutureExp-1, nStepsEpis-1)} gamma**(k-tau) * reward(k)
    if stepFutureExp <= nStepsEpis - 1:
        (sn, an) = experience[stepFutureExp].(state, action)
        G += gamma**(stepFutureExp - tau) * agent.read(StateActionGrid(sn, an))
    return G

Fixture: a synthetic 6-step, all-reward-1 SARSA experience chain, states
(0,1)..(5,1), action E throughout, last step terminal -- identical shape
to Java's ``getExperiences()``.
"""
import dataclasses

import pytest

from src.chapters.ch6.domain.trainer_dep.trainer_dependencies_multi_step import (
    TrainerDependenciesMultiStep,
    TrainerParametersMultiStepGrid,
)
from src.chapters.ch6.domain.trainers.during_episode import MultiStepMemoryUpdater
from src.chapters.ch6.implem.factory.trainer_dependencies_factory_splitting import (
    given_optimal_policy_splitting,
)
from src.chapters.ch6.implem.splitting.agent import AgentGridMultiStepLearnerPolicySplitting
from src.chapters.ch6.implem.splitting.start_state_supplier import (
    StartStateGridSupplierMostLeftSplitting,
)
from src.chapters.ch3.factory.environment_parameters_splitting_factory import (
    produce as produce_splitting_parameters,
)
from src.chapters.ch3.implem.environment_splitting_path import EnvironmentSplittingPath
from src.core.gridrl.action_grid import ActionGrid
from src.core.gridrl.agent_grid_parameters import AgentGridParameters
from src.core.gridrl.experience_grid import ExperienceGrid
from src.core.gridrl.state_grid import StateGrid
from src.core.gridrl.step_return_grid import StepReturnGrid

N_EPISODES = 200
LEARNING_RATE_START = 0.1
REWARD = 1.0
GAMMA_LOW = 0.5
LEARNING_RATE_ONE = 1.0
ACTION_IN_EXPERIENCE = ActionGrid.E
N_STEPS_HORIZON_3 = 3


def _experience_grid(x, is_terminal=False):
    return ExperienceGrid.of_sarsa(
        StateGrid.of(x, 1), ACTION_IN_EXPERIENCE,
        StepReturnGrid.of(StateGrid.of(x + 1, 1), is_fail=False, is_terminal=is_terminal, reward=REWARD),
        ACTION_IN_EXPERIENCE,
    )


def _experiences():
    return [_experience_grid(x) for x in range(N_STEPS_HORIZON_3 + 2)] + [
        _experience_grid(N_STEPS_HORIZON_3 + 2, is_terminal=True)
    ]


def _with_gamma(dependencies, gamma):
    return dataclasses.replace(
        dependencies,
        trainer_parameters=dataclasses.replace(dependencies.trainer_parameters, gamma=gamma),
    )


@pytest.fixture
def experiences():
    return _experiences()


@pytest.fixture
def updater1():
    dependencies = given_optimal_policy_splitting(1, N_EPISODES, LEARNING_RATE_START)
    return MultiStepMemoryUpdater.of(dependencies)


@pytest.fixture
def updater3():
    dependencies = given_optimal_policy_splitting(N_STEPS_HORIZON_3, N_EPISODES, LEARNING_RATE_START)
    return MultiStepMemoryUpdater.of(dependencies)


@pytest.fixture
def updater1_low_gamma():
    dependencies = given_optimal_policy_splitting(1, N_EPISODES, LEARNING_RATE_START)
    return MultiStepMemoryUpdater.of(_with_gamma(dependencies, GAMMA_LOW))


@pytest.fixture
def updater3_low_gamma():
    dependencies = given_optimal_policy_splitting(N_STEPS_HORIZON_3, N_EPISODES, LEARNING_RATE_START)
    return MultiStepMemoryUpdater.of(_with_gamma(dependencies, GAMMA_LOW))


def test_experiences_fixture_shape(experiences):
    assert len(experiences) == 6
    assert experiences[0].reward() == pytest.approx(1.0)


def test_untrained_agent_memory_reads_the_default_zero(updater1):
    agent = updater1.get_dependencies().agent
    assert agent.read(StateGrid.of(0, 1), ActionGrid.E) == pytest.approx(0.0)
    assert agent.read(StateGrid.of(0, 1), ActionGrid.N) == pytest.approx(0.0)
    assert agent.read(StateGrid.of(1, 1), ActionGrid.W) == pytest.approx(0.0)


def test_horizon_1_gamma_1_sequential_updates(updater1, experiences):
    agent = updater1.get_dependencies().agent
    updater1.update_agent_memory(1, experiences, LEARNING_RATE_ONE)
    updater1.update_agent_memory(0, experiences, LEARNING_RATE_ONE)

    assert agent.read(StateGrid.of(1, 1), ACTION_IN_EXPERIENCE) == pytest.approx(1.0)  # tau=1
    assert agent.read(StateGrid.of(0, 1), ACTION_IN_EXPERIENCE) == pytest.approx(2.0)  # tau=0, backs up from (1,1)


def test_horizon_3_gamma_1_sequential_updates(updater3, experiences):
    agent = updater3.get_dependencies().agent
    updater3.update_agent_memory(N_STEPS_HORIZON_3, experiences, LEARNING_RATE_ONE)
    updater3.update_agent_memory(0, experiences, LEARNING_RATE_ONE)
    updater3.update_agent_memory(5, experiences, LEARNING_RATE_ONE)

    assert agent.read(StateGrid.of(N_STEPS_HORIZON_3, 1), ACTION_IN_EXPERIENCE) == pytest.approx(3.0)  # tau=3
    assert agent.read(StateGrid.of(0, 1), ACTION_IN_EXPERIENCE) == pytest.approx(6.0)  # tau=0, backs up from (3,1)
    assert agent.read(StateGrid.of(5, 1), ACTION_IN_EXPERIENCE) == pytest.approx(1.0)  # tau=5, truncated (no bootstrap)


def test_horizon_1_gamma_half_sequential_updates(updater1_low_gamma, experiences):
    updater = updater1_low_gamma
    agent = updater.get_dependencies().agent
    updater.update_agent_memory(1, experiences, LEARNING_RATE_ONE)
    updater.update_agent_memory(0, experiences, LEARNING_RATE_ONE)

    assert agent.read(StateGrid.of(1, 1), ACTION_IN_EXPERIENCE) == pytest.approx(1.0)
    assert agent.read(StateGrid.of(0, 1), ACTION_IN_EXPERIENCE) == pytest.approx(1.5)


def test_horizon_3_gamma_half_sequential_updates_pins_the_explicit_gamma_power_bootstrap(
    updater3_low_gamma, experiences,
):
    """The load-bearing assertion: the bootstrap term at tau=0 must be
    scaled by gamma**backup_horizon (0.5**3), an EXPLICIT power applied by
    ReturnCalculator -- not folded into sum_rewards, which is itself only
    discounted WITHIN its own 3-step window."""
    updater = updater3_low_gamma
    agent = updater.get_dependencies().agent
    updater.update_agent_memory(N_STEPS_HORIZON_3, experiences, LEARNING_RATE_ONE)
    updater.update_agent_memory(0, experiences, LEARNING_RATE_ONE)

    window_sum = 1.0 + 1.0 / 2 + 1.0 / 4  # reward=1 at gamma^0, gamma^1, gamma^2
    assert agent.read(StateGrid.of(N_STEPS_HORIZON_3, 1), ACTION_IN_EXPERIENCE) == pytest.approx(window_sum)
    gamma_pow_3 = GAMMA_LOW ** N_STEPS_HORIZON_3
    expected_tau0 = window_sum + gamma_pow_3 * window_sum
    assert agent.read(StateGrid.of(0, 1), ACTION_IN_EXPERIENCE) == pytest.approx(expected_tau0)


# ---------------------------------------------------------------------------
# Additional test (not in Java): MultiStepMemoryUpdater bypasses agent.fit's
# td_max clipping entirely, since it writes directly to the memory.
# ---------------------------------------------------------------------------


def test_update_agent_memory_bypasses_the_agents_td_error_clipping():
    """ch6-analysis.md sections 6/10: MultiStepMemoryUpdater writes
    directly via ``agent.get_memory().write(...)``, NEVER calling
    ``agent.fit(...)`` -- so ``StateActionMemoryGrid.fit``'s td_max error
    clipping must NOT apply here. Build an agent with a deliberately tiny
    td_max so a (wrongly) clipped update would be numerically different
    from the correct, unclipped n-step return."""
    grid_parameters = produce_splitting_parameters()
    tiny_td_max_agent = AgentGridMultiStepLearnerPolicySplitting.of(
        AgentGridParameters(
            environment_name=EnvironmentSplittingPath.NAME,
            default_value_state_action=0.0,
            discount_factor=1.0,
            td_max=0.2,
        ),
        grid_parameters,
    )
    environment = EnvironmentSplittingPath.of(grid_parameters)
    trainer_parameters = TrainerParametersMultiStepGrid(
        n_steps_max=100, n_episodes=10, gamma=1.0,
        learning_rate_start_and_end=(0.1, 0.1),
        prob_random_action_start_and_end=(0.1, 0.1),
        backup_horizon=1,
    )
    dependencies = TrainerDependenciesMultiStep.of(
        tiny_td_max_agent, environment, trainer_parameters,
        StartStateGridSupplierMostLeftSplitting.create(),
    )
    updater = MultiStepMemoryUpdater.of(dependencies)
    experiences = [_experience_grid(0), _experience_grid(1, is_terminal=True)]

    # Unclipped n-step return at tau=0, horizon=1, gamma=1, untrained agent:
    # G = reward(0) + gamma^1 * Q((1,1),E) = 1.0 + 0 = 1.0
    # TD error = G - Q_old = 1.0 - 0.0 = 1.0, which EXCEEDS td_max=0.2 -- if this
    # routed through agent.fit (which clips), the written value would be 0.2, not 1.0.
    updater.update_agent_memory(0, experiences, LEARNING_RATE_ONE)

    value = tiny_td_max_agent.read(StateGrid.of(0, 1), ACTION_IN_EXPERIENCE)
    assert value == pytest.approx(1.0)
