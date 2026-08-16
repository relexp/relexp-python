"""Tests for chapters.ch11's ``AgentLunar`` -- the actor-critic agent
bundling a Gaussian-policy actor (RBF mean + RBF log-std) and an RBF
critic.

Java reference: chapters.ch11.domain.agent.core.AgentLunar
(C:\\JavaCode\\relexp-java\\src\\main\\java\\chapters\\ch11\\domain\\agent\\core\\AgentLunar.java),
translated from
C:\\JavaCode\\relexp-java\\src\\test\\java\\chapters\\ch11\\TestAgent.java.

Per ch11-analysis.md sections 4/10, ``AgentLunar.gradientMeanAndLogStd``
is translated as a SINGLE call to the existing
``NormalDistributionGradientCalculator.gradient(action, mean, std)``
(which already returns ``(grad_mean, grad_log_std)`` using ``std`` for
both denominators -- algebraically identical to Java's separate
``gradientMean``/``gradientLogStd(..., logStd)`` calls since
``std = exp(logStd)``). No chapter-local ``MeanAndLogStd`` type or raw
``actor_mean_and_log_std`` reader is introduced; ``read_actor`` (returning
``MeanAndStd``) is the only state-conditioned actor read needed for both
sampling and the gradient computation.

Assumed module paths (production code does not exist yet):
``src/chapters/ch11/domain/agent/agent_lunar.py`` (``AgentLunar`` with
``zero_weights(agent_parameters, trainer_parameters, env_parameters)``
factory; ``choose_action``/``choose_action_no_exploration(state) ->
float``; ``fit_critic(data: TrainDataErr)``/
``fit_actor(data_mean, data_std)``; ``read_critic(state) -> float``;
``read_actor(state) -> MeanAndStd``;
``gradient_mean_and_log_std(state, action) -> GradientMeanAndLogStd``;
attribute ``agent_parameters``),
``src/chapters/ch11/domain/environment/radial_basis_adapter.py``
(``as_input(state) -> list[float]``, position-then-speed order).
"""
import pytest

from src.chapters.ch11.domain.agent.agent_lunar import AgentLunar
from src.chapters.ch11.domain.environment.radial_basis_adapter import as_input
from src.chapters.ch11.domain.environment.state_lunar import StateLunar
from src.chapters.ch11.factory.lunar_agent_params_factory import new_default as new_default_agent_params
from src.chapters.ch11.factory.lunar_env_params_factory import produce_default as produce_default_env
from src.chapters.ch11.factory.trainer_params_factory import new_default as new_default_trainer_params
from src.core.gadget.training.train_data_err import TrainDataErr

ADV = 1


@pytest.fixture
def env_parameters():
    return produce_default_env()


@pytest.fixture
def agent(env_parameters):
    ap = new_default_agent_params(env_parameters)
    tp = new_default_trainer_params()
    return AgentLunar.zero_weights(ap, tp, env_parameters)


@pytest.fixture
def state_random(env_parameters):
    return StateLunar.random_pos_and_speed(env_parameters)


@pytest.fixture
def state_origin():
    return StateLunar.of(0.0, 0.0)


def _fit_critic(agent, state, value_target):
    data = TrainDataErr.empty()
    data.add_list_in(as_input(state), value_target)
    agent.fit_critic(data)


# ---------------------------------------------------------------------------
# Zero-weight critic reads zero everywhere
# ---------------------------------------------------------------------------


def test_read_critic_is_zero_for_a_zero_weight_agent(agent, state_random):
    assert agent.read_critic(state_random) == pytest.approx(0.0, abs=0.0)


# ---------------------------------------------------------------------------
# Gaussian-policy gradient sign checks -- RL correctness (wrong
# argmax/gradient-direction is exactly the class of bug this pins)
# ---------------------------------------------------------------------------


def test_gradient_at_action_equal_to_mean_is_zero_mean_and_minus_one_std(agent, state_random):
    action = agent.read_actor(state_random).mean
    grad = agent.gradient_mean_and_log_std(state_random, action)
    assert grad.mean == pytest.approx(0.0, abs=0.0)
    assert grad.std == pytest.approx(-ADV, abs=0.0)


def test_gradient_for_action_larger_than_mean_is_positive_both_ways(agent, state_random):
    action = agent.read_actor(state_random).mean + 5
    grad = agent.gradient_mean_and_log_std(state_random, action)
    assert grad.mean > 0.0
    assert grad.std > 0.0


def test_gradient_for_action_smaller_than_mean_is_negative_mean_positive_std(agent, state_random):
    action = agent.read_actor(state_random).mean - 5
    grad = agent.gradient_mean_and_log_std(state_random, action)
    assert grad.mean < 0.0
    assert grad.std > 0.0


# ---------------------------------------------------------------------------
# Exploration behavior
# ---------------------------------------------------------------------------


def test_choose_action_stays_within_3_std_of_the_mean(agent, state_random):
    mean = agent.read_actor(state_random).mean
    std = agent.read_actor(state_random).std
    action = agent.choose_action(state_random)
    assert action == pytest.approx(mean, abs=std * 3)


def test_choose_action_no_exploration_returns_exactly_the_mean(agent, state_random):
    """std forced to 0 for the sampler -- deterministic evaluation action,
    still routed through the sampler rather than a separate code path
    (ch11-analysis.md section 6)."""
    mean = agent.read_actor(state_random).mean
    action = agent.choose_action_no_exploration(state_random)
    assert action == pytest.approx(mean, abs=0.0)


# ---------------------------------------------------------------------------
# Actor/critic fitting -- direction of movement, RBF locality
# ---------------------------------------------------------------------------


def test_fit_actor_with_negative_advantage_weighted_action_moves_mean_down(agent, state_origin):
    action0 = agent.read_actor(state_origin).mean
    action_applied = -1
    data_mean = TrainDataErr.empty()
    data_mean.add_list_in(as_input(state_origin), action_applied * ADV)
    _fit_critic(agent, state_origin, 10)

    agent.fit_actor(data_mean, data_mean)

    action = agent.read_actor(state_origin).mean
    assert action < action0


def test_fit_actor_with_positive_advantage_weighted_action_moves_mean_up(agent, state_origin):
    action0 = agent.read_actor(state_origin).mean
    action_applied = 1
    data_mean = TrainDataErr.empty()
    data_mean.add_list_in(as_input(state_origin), action_applied * ADV)
    _fit_critic(agent, state_origin, 10)

    agent.fit_actor(data_mean, data_mean)

    action = agent.read_actor(state_origin).mean
    assert action > action0


def test_fit_critic_increases_the_value_at_the_fitted_state(agent, state_origin):
    value0 = agent.read_critic(state_origin)
    _fit_critic(agent, state_origin, 10)
    value = agent.read_critic(state_origin)
    assert value > value0


def test_fit_critic_one_state_leaves_a_different_state_unaffected(agent, state_origin):
    """RBF locality: fitting a value at one state should not move the
    value read at a distant state."""
    value0 = agent.read_critic(state_origin)
    _fit_critic(agent, state_origin, 10)
    value = agent.read_critic(state_origin)
    value_other = agent.read_critic(StateLunar.of(10.0, 0.0))
    assert value > value0
    assert value_other == pytest.approx(value0, abs=1e-4)


# ---------------------------------------------------------------------------
# RadialBasisAdapter.as_input -- position-then-speed order
# (ch11-analysis.md section 6: actor/critic kernel grids and the input
# vector must agree on axis order or they silently mismatch)
# ---------------------------------------------------------------------------


def test_as_input_orders_position_then_speed():
    state = StateLunar.of(2.5, -1.5)
    assert as_input(state) == pytest.approx([2.5, -1.5])
