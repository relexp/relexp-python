"""A tiny 1-input, 2-output linear ``DenseNetwork`` (no hidden layer):
plain linear regression with Adam, fit with MSE loss. The Adam updater's
learning rate is fixed at construction time and reused for every ``fit()``
call (Java constructs its DL4J ``Adam`` updater once with the trainer's
learning rate and never calls ``setLearningRate`` again for this network,
unlike the pendulum's ``AgentMemory``).
"""
from __future__ import annotations

from dataclasses import dataclass

from src.core.nextlevelrl.neural.dense_network import DenseNetwork

N_IN = 1
N_OUT = 2
SEED = 42


@dataclass
class BanditActionValueMemory:
    network: DenseNetwork
    learning_rate: float

    @staticmethod
    def create(learning_rate: float) -> "BanditActionValueMemory":
        return BanditActionValueMemory(
            DenseNetwork.of(n_inputs=N_IN, n_outputs=N_OUT, n_hidden_layers=0, seed=SEED), learning_rate)

    def fit(self, inputs: list[list[float]], targets: list[list[float]]) -> None:
        self.network.fit(inputs, targets, self.learning_rate)

    def predict(self, inputs: list[list[float]]) -> list[list[float]]:
        return self.network.predict(inputs)

    def loss(self) -> float:
        return self.network.loss()

    @property
    def n_inputs(self) -> int:
        return N_IN

    @property
    def n_outputs(self) -> int:
        return N_OUT
