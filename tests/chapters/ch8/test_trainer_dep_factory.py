"""Tests for the new ``chapters.ch8.factory.trainer_dep_factory``.

Java reference: chapters.ch8.factory.TrainerDepFactory
(C:\\JavaCode\\relexp-java\\src\\main\\java\\chapters\\ch8\\factory\\TrainerDepFactory.java).

No dedicated Java test file exists (exercised indirectly by
``TestCorrectPolicyWhenTrained`` via
``TrainerDepFactory.getTrainerDependenciesParking``). Added directly per
this agent's spec ("parameter handling") to pin down ch8-analysis.md
section 6's "all three schedules share time_end = env_params.max_steps"
detail -- there is no separate, independently-configurable horizon
parameter for exploration vs. learning rates. Getting this wrong (e.g.
hard-coding a different horizon, or reusing one schedule's max_steps for
another parameter's decay) would silently desynchronize the three
schedules from the actual training run length.
"""
import pytest

from src.chapters.ch8.domain.environment import start_state_supplier
from src.chapters.ch8.domain.environment.fee_enum import FeeEnum
from src.chapters.ch8.factory import (
    agent_parking_parameters_factory,
    parking_parameters_factory,
    trainer_dep_factory,
    trainer_parameters_factory,
)


@pytest.fixture
def env_par():
    return parking_parameters_factory.for_test()  # max_steps=10


@pytest.fixture
def dependencies(env_par):
    agent_par = agent_parking_parameters_factory.for_test()
    tp = trainer_parameters_factory.for_running()
    start_sup = start_state_supplier.of_defined(0, FeeEnum.NotCharging)
    return trainer_dep_factory.get_trainer_dependencies_parking(agent_par, env_par, tp, start_sup)


def test_builds_an_agent_and_environment(dependencies):
    assert dependencies.agent is not None
    assert dependencies.environment is not None


def test_all_three_decay_schedules_share_the_environments_max_steps_as_their_horizon(dependencies, env_par):
    assert dependencies.prob_random_decay.time_end == pytest.approx(env_par.max_steps)
    assert dependencies.learning_rate_decay.time_end == pytest.approx(env_par.max_steps)
    assert dependencies.learning_rate_reward_decay.time_end == pytest.approx(env_par.max_steps)


def test_prob_random_pass_through_matches_the_decay_schedule(dependencies, env_par):
    for t in (0, 3, env_par.max_steps):
        assert dependencies.prob_random(t) == pytest.approx(dependencies.prob_random_decay.calc_out(t))


def test_learning_rate_pass_through_matches_the_decay_schedule(dependencies, env_par):
    for t in (0, 3, env_par.max_steps):
        assert dependencies.learning_rate(t) == pytest.approx(dependencies.learning_rate_decay.calc_out(t))


def test_learning_rate_avg_reward_pass_through_matches_the_decay_schedule(dependencies, env_par):
    for t in (0, 3, env_par.max_steps):
        assert dependencies.learning_rate_avg_reward(t) == pytest.approx(
            dependencies.learning_rate_reward_decay.calc_out(t))


def test_start_state_supplier_produces_the_defined_start_state(dependencies):
    state = dependencies.start_state_supplier()
    assert state.n_occupied == 0
    assert state.fee == FeeEnum.NotCharging
