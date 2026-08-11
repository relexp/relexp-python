"""The dependency bundle every ch6 trainer is driven from.

``TrainerDependenciesMultiStep`` derives its learning-rate/exploration
decay schedules from ``trainer_parameters`` in ``__post_init__``, so
``dataclasses.replace(...)`` (used by tests to swap ``gamma`` or the
``agent``) correctly recomputes them. Unlike Java's ``TrainerDependenciesMultiStep``,
no shared, stateful step ``Counter`` is stored here -- both
``EpisodeGeneratorGrid`` and the during-episode trainer's
``ExperienceListCreator`` build their own fresh, local counter per episode
instead (a deliberate simplification, see ch6-conversion-notes.md; the
observable bound -- ``n_steps_max``, reset per episode -- is unaffected).
"""
from __future__ import annotations

from dataclasses import dataclass, field

from src.chapters.ch6.domain.trainer_dep.multi_step_result import MultiStepResultGrid
from src.core.gadget.math.logarithmic_decay import LogarithmicDecay
from src.core.gridrl.environment_grid import EnvironmentGridI
from src.core.gridrl.start_state_supplier_grid import StartStateSupplierGridI
from src.core.gridrl.state_grid import StateGrid


@dataclass
class TrainerParametersMultiStepGrid:
    n_steps_max: int
    n_episodes: int
    gamma: float
    learning_rate_start_and_end: tuple[float, float]
    prob_random_action_start_and_end: tuple[float, float]
    backup_horizon: int


@dataclass
class TrainerDependenciesMultiStep:
    agent: object  # AgentGridMultiStepI (Protocol; left untyped to avoid an import cycle)
    environment: EnvironmentGridI
    trainer_parameters: TrainerParametersMultiStepGrid
    start_state_supplier: StartStateSupplierGridI
    _dec_learning_rate: LogarithmicDecay = field(init=False, repr=False, compare=False)
    _dec_prob_random_action: LogarithmicDecay = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        tp = self.trainer_parameters
        lr_start, lr_end = tp.learning_rate_start_and_end
        pr_start, pr_end = tp.prob_random_action_start_and_end
        self._dec_learning_rate = LogarithmicDecay.of(lr_start, lr_end, tp.n_episodes)
        self._dec_prob_random_action = LogarithmicDecay.of(pr_start, pr_end, tp.n_episodes)

    @staticmethod
    def of(agent, environment: EnvironmentGridI, trainer_parameters: TrainerParametersMultiStepGrid,
           start_state_supplier: StartStateSupplierGridI) -> "TrainerDependenciesMultiStep":
        return TrainerDependenciesMultiStep(agent, environment, trainer_parameters, start_state_supplier)

    def get_start_state(self) -> StateGrid:
        return self.start_state_supplier.get_start_state()

    def backup_horizon(self) -> int:
        return self.trainer_parameters.backup_horizon

    def calc_learning_rate(self, i: int) -> float:
        return self._dec_learning_rate.calc_out(i)

    def calc_prob_random_action(self, i: int) -> float:
        return self._dec_prob_random_action.calc_out(i)

    def fit_agent(self, msr_at_step: MultiStepResultGrid, learning_rate: float) -> None:
        self.agent.fit(msr_at_step, learning_rate)
