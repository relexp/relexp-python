"""Builds ``TrainerDependenciesParking``: a fresh agent + environment, and
three ``LogarithmicDecay`` schedules all sharing ``env_par.max_steps`` as
their horizon -- there is no independently-configurable horizon for
exploration vs. learning-rate decay.
"""
from __future__ import annotations

from src.chapters.ch8.domain.agent.agent_parking import AgentParking
from src.chapters.ch8.domain.agent.agent_parking_parameters import AgentParkingParameters
from src.chapters.ch8.domain.environment.environment_parking import EnvironmentParking
from src.chapters.ch8.domain.environment.parking_parameters import ParkingParameters
from src.chapters.ch8.domain.environment.start_state_supplier import StartStateSupplier
from src.chapters.ch8.domain.trainer.trainer_dependencies_parking import TrainerDependenciesParking
from src.chapters.ch8.domain.trainer.trainer_parameters_parking import TrainerParametersParking
from src.core.gadget.math.logarithmic_decay import LogarithmicDecay


def get_trainer_dependencies_parking(
        agent_par: AgentParkingParameters,
        env_par: ParkingParameters,
        tp: TrainerParametersParking,
        start_sup: StartStateSupplier) -> TrainerDependenciesParking:
    return TrainerDependenciesParking(
        agent=AgentParking.of(agent_par),
        environment=EnvironmentParking.of(env_par),
        trainer_parameters=tp,
        start_state_supplier=start_sup,
        prob_random_decay=_decaying(tp.prob_random_action_start_end, env_par.max_steps),
        learning_rate_decay=_decaying(tp.learning_rate_action_value_start_end, env_par.max_steps),
        learning_rate_reward_decay=_decaying(tp.learning_rate_reward_average_start_end, env_par.max_steps),
    )


def _decaying(start_end: tuple[float, float], max_steps: int) -> LogarithmicDecay:
    out_start, out_end = start_end
    return LogarithmicDecay.of(out_start, out_end, max_steps)
