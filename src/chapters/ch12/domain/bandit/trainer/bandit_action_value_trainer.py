"""Trains the tiny neural bandit memory: each epoch builds a batch, fits,
and records ``(loss, value_left, value_right)``.

Key feature (matches Java's ``getTargetBatchStartingFromPredictionsToNotAffectNonAppliedActions``
comment verbatim): the training batch's labels for EVERY row start from the
network's OWN CURRENT predictions on the all-ones dummy input, and only the
SAMPLED action's column is overwritten with the observed reward -- so
gradient only flows through the taken action's output. A naive "set all
outputs to a TD target" implementation would be wrong.
"""
from __future__ import annotations

from dataclasses import dataclass, field

from src.chapters.ch12.domain.bandit.trainer.bandit_trainer_dependencies import BanditTrainerDependencies
from src.chapters.ch12.plotting.bandit_neural_recorder import BanditNeuralRecorder
from src.chapters.ch12.plotting.measures_bandit_neural import MeasuresBanditNeural

DUMMY_INPUT = [[1.0]]


@dataclass
class BanditActionValueTrainer:
    dependencies: BanditTrainerDependencies
    recorder: BanditNeuralRecorder = field(default_factory=BanditNeuralRecorder.empty)

    @staticmethod
    def create(dependencies: BanditTrainerDependencies) -> "BanditActionValueTrainer":
        return BanditActionValueTrainer(dependencies, BanditNeuralRecorder.empty())

    def train(self) -> None:
        memory = self.dependencies.memory
        tp = self.dependencies.trainer_parameters
        for _epoch in range(tp.n_epochs):
            inputs, targets = self._create_train_data_batch(tp.batch_size)
            memory.fit(inputs, targets)
            output = memory.predict(DUMMY_INPUT)
            measures = MeasuresBanditNeural(loss=memory.loss(), value_left=output[0][0], value_right=output[0][1])
            self.recorder.add(measures)

    def _create_train_data_batch(self, batch_size: int) -> tuple[list[list[float]], list[list[float]]]:
        memory = self.dependencies.memory
        inputs = [[1.0] for _ in range(batch_size)]
        # Forward pass to get predicted Q-values -- start from predictions.
        targets = [list(row) for row in memory.predict(inputs)]
        for i in range(batch_size):
            action = self.dependencies.get_action_zero_or_one()
            label = self.dependencies.get_value_of_action(action)
            targets[i][action] = label
        return inputs, targets
