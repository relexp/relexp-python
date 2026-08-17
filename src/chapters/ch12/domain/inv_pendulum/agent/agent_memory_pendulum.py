"""Neural Q-value network wrapper around the shared ``DenseNetwork`` core
module.

Java's ``AgentMemory`` always builds one implicit ReLU input/hidden layer
of width ``nHiddenUnits`` before its configured ``nHiddenLayers``
additional ones -- even the shipped ``nHiddenLayers=0`` presets are never
a pure linear map in Java. ``DenseNetwork``'s own ``n_hidden_layers=0``
means "no hidden layer at all" (a pure affine map), so this wrapper
constructs its network with ``n_hidden_layers = agent_parameters.n_hidden_layers
+ 1`` to faithfully reproduce Java's actual topology (see
claude/translation/ch12-test-notes.md ## 1a).
"""
from __future__ import annotations

from dataclasses import dataclass

from src.chapters.ch12.domain.inv_pendulum.agent.agent_parameters_pendulum import AgentParameters
from src.chapters.ch12.domain.inv_pendulum.trainer.trainer_parameters_pendulum import TrainerParameters
from src.core.nextlevelrl.neural.dense_network import DenseNetwork

SEED = 42


@dataclass
class AgentMemory:
    model: DenseNetwork

    @staticmethod
    def of(ap: AgentParameters, tp: TrainerParameters) -> "AgentMemory":
        del tp  # only the (per-call) learning rate matters, not construction-time state
        return AgentMemory(DenseNetwork.of(
            n_inputs=ap.n_inputs,
            n_outputs=ap.n_outputs,
            n_hidden_layers=ap.n_hidden_layers + 1,
            n_hidden_units=ap.n_hidden_units,
            seed=SEED,
        ))

    def fit(self, inputs: list[list[float]], targets: list[list[float]], lr: float) -> None:
        self.model.fit(inputs, targets, lr)

    def loss(self) -> float:
        return self.model.loss()

    def copy(self, other: "AgentMemory") -> None:
        self.model.copy(other.model)

    def predict(self, inputs: list[list[float]]) -> list[list[float]]:
        return self.model.predict(inputs)
