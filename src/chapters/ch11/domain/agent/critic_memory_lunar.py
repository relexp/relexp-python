"""The critic's memory: a single RBF network estimating state value V(s)."""
from __future__ import annotations

from dataclasses import dataclass

from src.chapters.ch11.domain.agent.agent_parameters_lunar import AgentParameters
from src.chapters.ch11.domain.environment.lunar_parameters import LunarParameters
from src.chapters.ch11.domain.environment.radial_basis_adapter import as_input
from src.chapters.ch11.domain.environment.state_lunar import StateLunar
from src.chapters.ch11.domain.trainer.trainer_parameters_lunar import TrainerParameters
from src.chapters.ch11.factory.rbf_memory_factory import create_memory_many_centers
from src.core.gadget.training.train_data_err import TrainDataErr
from src.core.nextlevelrl.radial_basis.rbf_network import RbfNetwork


@dataclass
class CriticMemoryLunar:
    memory: RbfNetwork
    trainer_parameters: TrainerParameters

    @staticmethod
    def zero_weights(ap: AgentParameters, tp: TrainerParameters, ep: LunarParameters) -> "CriticMemoryLunar":
        memory = create_memory_many_centers(ap, ep, tp.learning_rate_critic)
        return CriticMemoryLunar(memory, tp)

    def read(self, state: StateLunar) -> float:
        return self.memory.out_put(as_input(state))

    def fit(self, data: TrainDataErr) -> None:
        self.memory.fit_from_errors(data, self.trainer_parameters.n_fits)
