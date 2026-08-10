"""The stateful bundle both chapter-4 one-step TD trainers drive directly.

Java reference: core.gridrl.TrainerGridDependencies
(C:\\JavaCode\\relexp-java\\src\\main\\java\\core\\gridrl\\TrainerGridDependencies.java)

Wraps ``agent``/``environment``/``trainer_parameters``/
``start_state_supplier``/``informer_params`` plus derived state built by
``.of(...)``: ``lr_and_prob_rand_decay`` (two independent
``LogarithmicDecay`` schedules), ``counters`` (step + episode caps), and
``experiences`` (a mutable per-episode experience buffer). Both
``TrainerOneStepTdQLearning`` and ``TrainerOneStepTdSarsa`` drive their
episode loops entirely through this object's convenience methods
(ch4-analysis.md section 4/10 -- "a large, stateful god object... resist
the urge to clean up its API surface", since both trainers are written
against its exact mutation sequence).

Java's ``CpuTimer timer`` field is dropped: it is purely a wall-clock
logging concern with no RL-behavioral role (ch4-analysis.md section 4/10;
no test exercises a timer/``clear_timer`` method). Java's
``StartStateGridSupplierI`` parameter type is structurally identical to
the already-translated ``StartStateSupplierGridI`` Protocol, so no second
Protocol is introduced (ch4-analysis.md section 4/10 -- both are near-
duplicate Java interfaces, flagged there as a Java-internal
inconsistency, not translated as two Python types).
"""
from __future__ import annotations

from dataclasses import dataclass, field

from src.core.gridrl.action_grid import ActionGrid
from src.core.gridrl.agent_grid import AgentGridI
from src.core.gridrl.environment_grid import EnvironmentGridI
from src.core.gridrl.experience_grid import ExperienceGrid
from src.core.gridrl.informer_grid_params import InformerGridParamsI
from src.core.gridrl.start_state_supplier_grid import StartStateSupplierGridI
from src.core.gridrl.state_grid import StateGrid
from src.core.gridrl.step_return_grid import StepReturnGrid
from src.core.gridrl.trainer_grid_parameters import TrainerGridParameters
from src.core.learninggadgets.lr_and_prob_rand_decay import LrAndProbRandDecay
from src.core.learninggadgets.step_and_epis_counter import StepAndEpisCounter
from src.core.plotting_rl.progress_plotting.progress_measures import ProgressMeasures
from src.core.plotting_rl.progress_plotting.progress_measures_extractor_grid import (
    ProgressMeasuresExtractorGrid,
)


@dataclass
class TrainerGridDependencies:
    agent: AgentGridI
    environment: EnvironmentGridI
    trainer_parameters: TrainerGridParameters
    start_state_supplier: StartStateSupplierGridI
    informer_params: InformerGridParamsI
    lr_and_prob_rand_decay: LrAndProbRandDecay
    counters: StepAndEpisCounter
    experiences: list[ExperienceGrid] = field(default_factory=list)

    @staticmethod
    def of(agent: AgentGridI,
           environment: EnvironmentGridI,
           trainer_parameters: TrainerGridParameters,
           start_state_supplier: StartStateSupplierGridI,
           informer_params: InformerGridParamsI) -> "TrainerGridDependencies":
        return TrainerGridDependencies(
            agent=agent,
            environment=environment,
            trainer_parameters=trainer_parameters,
            start_state_supplier=start_state_supplier,
            informer_params=informer_params,
            lr_and_prob_rand_decay=LrAndProbRandDecay.of(trainer_parameters),
            counters=StepAndEpisCounter.of(trainer_parameters),
            experiences=[],
        )

    def get_start_state(self) -> StateGrid:
        return self.start_state_supplier.get_start_state()

    def is_terminal(self, s: StateGrid) -> bool:
        return self.informer_params.is_terminal(s)

    def get_nof_episodes(self) -> int:
        return self.trainer_parameters.n_episodes

    def max_nof_steps(self) -> int:
        return self.trainer_parameters.n_steps_max

    def is_correct_environment_names_for_parameters(self) -> bool:
        name = self.environment.name()
        return (self.agent.agent_parameters.environment_name == name
                and self.trainer_parameters.environment_name == name
                and self.start_state_supplier.environment_name() == name)

    def choose_action(self, s: StateGrid, ei: int) -> ActionGrid:
        return self.agent.choose_action(s, self._prob_random_decay().calc_out(ei))

    def learning_rate(self, ei: int) -> float:
        return self._lr_decay().calc_out(ei)

    def prob_random(self, ei: int) -> float:
        return self._prob_random_decay().calc_out(ei)

    def update_agent_memory_from_experience(self, e: ExperienceGrid, ei: int) -> None:
        self.agent.fit_memory(e, self._lr_decay().calc_out(ei))

    def not_terminal_state_and_not_too_many_steps(self, s: StateGrid) -> bool:
        return not self.is_terminal(s) and self.counters.step_counter.is_not_exceeded()

    def increase_step_counter(self) -> None:
        self.counters.step_counter.increase()

    def take_action(self, s: StateGrid, action: ActionGrid) -> StepReturnGrid:
        return self.environment.step(s, action)

    def reset_before_episode(self) -> None:
        self.counters.step_counter.reset()
        self.experiences.clear()

    def save_experience_for_recording(self, e: ExperienceGrid) -> None:
        self.experiences.append(e)

    def get_progress_measures(self) -> ProgressMeasures:
        factory = ProgressMeasuresExtractorGrid.of(self)
        return factory.produce(self.experiences)

    def _lr_decay(self):
        return self.lr_and_prob_rand_decay.lr_decay

    def _prob_random_decay(self):
        return self.lr_and_prob_rand_decay.prob_decay
