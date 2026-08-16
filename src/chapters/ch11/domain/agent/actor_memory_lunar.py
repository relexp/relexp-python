"""The Gaussian policy's memory: two RBF networks sharing one kernel grid,
one for the mean action and one for log-std (log parameterization keeps
std positive via ``exp``, and gives a simpler gradient).

The mean memory starts at zero weights (mean action 0 everywhere); the
log-std memory starts with EVERY weight set to the constant
``agent_parameters.init_weight_log_std`` rather than zero, which is how
the actor's initial exploration spread is set to a specific starting
value instead of ``exp(0) == 1``. Both memories are fit with the SAME
learning rate (``trainer_parameters.learning_rate_actor``) -- there is no
independent std learning rate.
"""
from __future__ import annotations

from dataclasses import dataclass

from src.chapters.ch11.domain.agent.agent_parameters_lunar import AgentParameters
from src.chapters.ch11.domain.environment.lunar_parameters import LunarParameters
from src.chapters.ch11.domain.environment.radial_basis_adapter import as_input
from src.chapters.ch11.domain.environment.state_lunar import StateLunar
from src.chapters.ch11.domain.trainer.trainer_parameters_lunar import TrainerParameters
from src.chapters.ch11.factory.rbf_memory_factory import create_memory_many_centers
from src.core.gadget.math.mean_and_std import MeanAndStd
from src.core.gadget.training.train_data_err import TrainDataErr
from src.core.nextlevelrl.radial_basis.rbf_network import RbfNetwork

import math


@dataclass
class ActorMemoryLunar:
    memory_mean: RbfNetwork
    memory_log_std: RbfNetwork
    trainer_parameters: TrainerParameters

    @staticmethod
    def create(ap: AgentParameters, tp: TrainerParameters, ep: LunarParameters) -> "ActorMemoryLunar":
        memory_mean = create_memory_many_centers(ap, ep, tp.learning_rate_actor)
        memory_log_std = create_memory_many_centers(ap, ep, tp.learning_rate_actor)
        memory_log_std.set_weights([ap.init_weight_log_std] * memory_mean.n_kernels())
        return ActorMemoryLunar(memory_mean, memory_log_std, tp)

    def fit(self, data_mean: TrainDataErr, data_std: TrainDataErr) -> None:
        self.memory_mean.fit_from_errors(data_mean, self.trainer_parameters.n_fits)
        self.memory_log_std.fit_from_errors(data_std, self.trainer_parameters.n_fits)

    def actor_mean_and_std(self, state: StateLunar) -> MeanAndStd:
        in_ = as_input(state)
        return MeanAndStd.of(self.memory_mean.out_put(in_), math.exp(self.memory_log_std.out_put(in_)))
