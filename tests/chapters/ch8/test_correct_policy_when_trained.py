"""The chapter's key regression test: trains two FULL ``for_running()``-scale
agents (100,000 steps each) and asserts the exact learned greedy policy.

Java reference: TestCorrectPolicyWhenTrained.java
(C:\\JavaCode\\relexp-java\\src\\test\\java\\chapters\\ch8\\TestCorrectPolicyWhenTrained.java).

Per ch8-analysis.md section 7's explicit guidance: ported faithfully as a
SLOW, full-scale regression test -- ``max_steps`` is NOT shrunk for
speed, since the expected-policy table below is tuned to the specific
full-scale training outcome (economically sensible behavior only emerges
after enough training: reject low/no-fee customers once the lot is
nearly full, but always accept when a higher fee is being charged).
Shrinking the workload here would silently turn this from "does the
algorithm converge to the right policy" into "does untrained noise happen
to match a table" -- exactly the kind of tolerance-widening/assertion-
weakening this agent's spec forbids.

This test trains ONCE per fee level (module-scoped fixtures, mirroring
Java's ``@BeforeAll``) and is expected to take a while to run -- it is
intentionally NOT part of the fast unit-test loop and should be run
separately/selectively (e.g. ``pytest -k correct_policy``) rather than on
every save.
"""
import dataclasses

import pytest

from src.chapters.ch8.domain.environment.fee_enum import FeeEnum
from src.chapters.ch8.domain.environment.start_state_supplier import zero_occup_random_fee
from src.chapters.ch8.domain.environment.state_parking import StateParking
from src.chapters.ch8.domain.trainer.trainer_parking import TrainerParking
from src.chapters.ch8.factory import (
    agent_parking_parameters_factory,
    parking_parameters_factory,
    trainer_dep_factory,
    trainer_parameters_factory,
)

FEE_CHARGING_2 = 2.0  # shall give one rejection at (n_occup, fee)=(4, NotCharging)
FEE_CHARGING_3 = 3.0  # shall give two rejections at (n_occup, fee)=(3, NotCharging), (4, NotCharging)


def _trained_agent(fee_charging: float):
    agent_par = agent_parking_parameters_factory.for_running()
    env_par = dataclasses.replace(parking_parameters_factory.for_running(), fee_charging=fee_charging)
    tp = trainer_parameters_factory.for_running()
    start_sup = zero_occup_random_fee(env_par)
    dependencies = trainer_dep_factory.get_trainer_dependencies_parking(agent_par, env_par, tp, start_sup)
    trainer = TrainerParking.of(dependencies)
    trainer.train()
    return dependencies.agent


@pytest.fixture(scope="module")
def agent_fee_2():
    return _trained_agent(FEE_CHARGING_2)


@pytest.fixture(scope="module")
def agent_fee_3():
    return _trained_agent(FEE_CHARGING_3)


FEE_2_EXPECTED_ACTIONS = [
    (1, FeeEnum.NotCharging, "A"),
    (2, FeeEnum.NotCharging, "A"),
    (3, FeeEnum.NotCharging, "A"),
    (4, FeeEnum.NotCharging, "R"),
    (1, FeeEnum.Charging, "A"),
    (2, FeeEnum.Charging, "A"),
    (3, FeeEnum.Charging, "A"),
    (4, FeeEnum.Charging, "A"),
]

FEE_3_EXPECTED_ACTIONS = [
    (1, FeeEnum.NotCharging, "A"),
    (2, FeeEnum.NotCharging, "A"),
    (3, FeeEnum.NotCharging, "R"),
    (4, FeeEnum.NotCharging, "R"),
    (1, FeeEnum.Charging, "A"),
    (2, FeeEnum.Charging, "A"),
    (3, FeeEnum.Charging, "A"),
    (4, FeeEnum.Charging, "A"),
]


@pytest.mark.parametrize("n_occup, fee, expected_letter", FEE_2_EXPECTED_ACTIONS)
def test_given_fee_2_when_trained_then_correct_actions(agent_fee_2, n_occup, fee, expected_letter):
    state = StateParking.of_start(n_occup, fee)
    action = agent_fee_2.choose_action_no_exploration(state)
    assert action.letter == expected_letter


@pytest.mark.parametrize("n_occup, fee, expected_letter", FEE_3_EXPECTED_ACTIONS)
def test_given_fee_3_when_trained_then_correct_actions(agent_fee_3, n_occup, fee, expected_letter):
    state = StateParking.of_start(n_occup, fee)
    action = agent_fee_3.choose_action_no_exploration(state)
    assert action.letter == expected_letter
