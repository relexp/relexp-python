"""Assembles the Blocked Road Lane runner's dependencies (4 trained variants).

Java reference: chapters.ch4.implem.blocked_road_lane.factory.RoadRunnerFactory
(C:\\JavaCode\\relexp-java\\src\\main\\java\\chapters\\ch4\\implem\\blocked_road_lane\\factory\\
 RoadRunnerFactory.java)

All four variants derive from one ``base_dep`` (high-learning-rate,
discount 1.0, fixed fail reward) via ``dataclasses.replace`` -- Python's
idiomatic equivalent of Java's ``@With`` wither
(``baseDep.withX(...)``). This is a literal, field-by-field shallow copy,
matching Java's Lombok-generated wither EXACTLY, including a subtle,
verified-against-Java-source quirk worth flagging:

``ql_low_learning = dataclasses.replace(base_dep, trainer_parameters=...)``
only swaps the ``trainer_parameters`` FIELD -- it does NOT recompute
``lr_and_prob_rand_decay`` (built once, from ``base_dep``'s HIGH-learning
trainer parameters, inside the original ``TrainerGridDependencies.of(...)``
call). Java's ``TrainerGridDependencies`` record behaves identically
(``@With`` is a shallow, field-only replace with no recomputation logic).
The practical effect: the "low learning" variant's `.trainer_parameters`
attribute correctly reports the low-learning-rate config (used by
``get_nof_episodes()``/``is_correct_environment_names_for_parameters()``),
but the ACTUAL learning-rate/prob-random values consumed during training
(via ``choose_action``/``update_agent_memory_from_experience``) still come
from the shared, unrecomputed HIGH-learning decay schedule inherited from
``base_dep``. This looks like a bug, but it is Java's real, verified
behavior -- preserved here exactly rather than "fixed" by rebuilding a
fresh ``TrainerGridDependencies.of(...)`` for the low-learning variant
(which would silently diverge from what the Java book code actually
trains). See the chapter-4 conversion notes for the full discussion.

``qlHighLearningDiscD9``/``qlStochasticFailReward`` are unaffected by this
quirk -- they only swap ``agent``/``environment`` respectively, and the
agent's own ``discount_factor``/the environment's own reward sampling are
read directly (not through the shared decay schedule), so those two
variants behave exactly as their names suggest.
"""
from __future__ import annotations

import dataclasses
from dataclasses import dataclass

from src.chapters.ch4.domain.agent.agent_q_learning_grid import AgentQLearningGrid
from src.chapters.ch4.domain.trainer.trainer_one_step_td_q_learning import (
    TrainerOneStepTdQLearning,
)
from src.chapters.ch4.implem.blocked_road_lane.core.environment_road import EnvironmentRoad
from src.chapters.ch4.implem.blocked_road_lane.core.informer_road_params import InformerRoadParams
from src.chapters.ch4.implem.blocked_road_lane.factory.agent_grid_parameters_factory_road import (
    produce_base as produce_agent_params_base,
    produce_disc_d9 as produce_agent_params_disc_d9,
)
from src.chapters.ch4.implem.blocked_road_lane.factory.factory_environment_parameters_road import (
    produce_road_fixed_fail_reward,
    produce_road_random_reward,
)
from src.chapters.ch4.implem.blocked_road_lane.factory.trainer_parameters_factory_road import (
    produce_high_learning_rate_and_exploration,
    produce_low_learning_high_exploration,
)
from src.chapters.ch4.implem.blocked_road_lane.start_state_suppliers import (
    StartStateSupplierRoadMostLeftAnyLane,
)
from src.core.gridrl.trainer_grid_dependencies import TrainerGridDependencies

N_EPISODES = 5_000


@dataclass
class Dependencies:
    ql_high_learning: TrainerGridDependencies
    ql_low_learning: TrainerGridDependencies
    ql_high_learning_disc_d9: TrainerGridDependencies
    ql_stochastic_fail_reward: TrainerGridDependencies


@dataclass
class Trainers:
    ql_high_learning: TrainerOneStepTdQLearning
    ql_low_learning: TrainerOneStepTdQLearning
    ql_high_learning_disc_d9: TrainerOneStepTdQLearning
    ql_stochastic_fail_reward: TrainerOneStepTdQLearning

    def train(self) -> None:
        self.ql_high_learning.train()
        self.ql_low_learning.train()
        self.ql_high_learning_disc_d9.train()
        self.ql_stochastic_fail_reward.train()


def produce_trainers(dependencies: Dependencies) -> Trainers:
    return Trainers(
        ql_high_learning=TrainerOneStepTdQLearning.of(dependencies.ql_high_learning),
        ql_low_learning=TrainerOneStepTdQLearning.of(dependencies.ql_low_learning),
        ql_high_learning_disc_d9=TrainerOneStepTdQLearning.of(dependencies.ql_high_learning_disc_d9),
        ql_stochastic_fail_reward=TrainerOneStepTdQLearning.of(dependencies.ql_stochastic_fail_reward),
    )


def produce_dependencies(n_episodes: int = N_EPISODES) -> Dependencies:
    env_params = produce_road_fixed_fail_reward()
    environment = EnvironmentRoad.of(env_params)
    env_params_stochastic = produce_road_random_reward()
    environment_stochastic = EnvironmentRoad.of(env_params_stochastic)
    informer = InformerRoadParams.create(env_params)
    agent_params_ql = produce_agent_params_base()
    agent_params_ql_disc_d9 = produce_agent_params_disc_d9()
    trainer_params_low_learn_high_exp = dataclasses.replace(
        produce_low_learning_high_exploration(), n_episodes=n_episodes)
    trainer_params_high_learn_high_exp = dataclasses.replace(
        produce_high_learning_rate_and_exploration(), n_episodes=n_episodes)
    start_state_supplier = StartStateSupplierRoadMostLeftAnyLane.create()

    base_dep = TrainerGridDependencies.of(
        AgentQLearningGrid.of(agent_params_ql, informer), environment,
        trainer_params_high_learn_high_exp, start_state_supplier, informer)

    return Dependencies(
        ql_high_learning=base_dep,
        ql_low_learning=dataclasses.replace(
            base_dep, trainer_parameters=trainer_params_low_learn_high_exp),
        ql_high_learning_disc_d9=dataclasses.replace(
            base_dep, agent=AgentQLearningGrid.of(agent_params_ql_disc_d9, informer)),
        ql_stochastic_fail_reward=dataclasses.replace(base_dep, environment=environment_stochastic),
    )
