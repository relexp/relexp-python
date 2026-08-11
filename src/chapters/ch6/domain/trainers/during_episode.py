"""State-action control with updates fired WHILE the episode is running.

As soon as ``tau = len(experiences) - 1 - backup_horizon >= 0`` (i.e.
``backup_horizon`` steps have accumulated since ``tau``), the update for
``tau`` fires immediately, using online-accumulated Q-values at that
moment -- no first-visit gating at all (every ``tau`` in range is updated
unconditionally), unlike the after-episode trainer. After the episode ends,
a final flush applies updates for any remaining ``tau`` near the tail that
the online loop didn't reach yet.
"""
from __future__ import annotations

from src.chapters.ch6.domain.trainer_dep.return_calculator import ReturnCalculator
from src.chapters.ch6.plotting.progress_measures_extractor_during import (
    ProgressMeasuresExtractorDuring,
)
from src.core.gadget.cond.counter import Counter
from src.core.gridrl.experience_grid import ExperienceGrid
from src.core.gridrl.state_action_grid import StateActionGrid
from src.core.plotting_rl.progress_plotting.recorder_progress_measures import (
    RecorderProgressMeasures,
)


class MultiStepMemoryUpdater:
    """Updates the agent's memory using the n-step Sarsa return at ``tau``.

    Writes directly to ``agent.get_memory().write(...)``, bypassing
    ``agent.fit(...)``/``agent.calculate_value_target(...)`` entirely --
    always a plain ``Q(s,a) += lr * (G - Q(s,a))`` state-action update,
    regardless of which concrete agent is plugged in. This means it never
    applies the agent memory's own td-error clipping (real Java behavior,
    preserved as-is; see test_multi_step_memory_updater.py).
    """

    def __init__(self, dependencies, return_calculator: ReturnCalculator) -> None:
        self.dependencies = dependencies
        self.return_calculator = return_calculator

    @staticmethod
    def of(dependencies) -> "MultiStepMemoryUpdater":
        return MultiStepMemoryUpdater(dependencies, ReturnCalculator.of(dependencies))

    def get_dependencies(self):
        return self.dependencies

    def update_agent_memory(self, tau: int, experiences: list[ExperienceGrid], learning_rate: float) -> None:
        self._check_tau(tau, experiences)
        sum_of_rewards = self.return_calculator.calculate_return_at_tau(tau, experiences)
        self._write_update(experiences[tau], sum_of_rewards, learning_rate)

    @staticmethod
    def _check_tau(tau: int, experiences: list[ExperienceGrid]) -> None:
        if not (0 <= tau < len(experiences)):
            raise ValueError(f"tau out of bounds, tau={tau}, nExperiences={len(experiences)}")

    def _write_update(self, experience_at_tau: ExperienceGrid, sum_of_rewards: float, learning_rate: float) -> None:
        agent = self.dependencies.agent
        s, a = experience_at_tau.state, experience_at_tau.action
        sa_value = agent.read(s, a)
        value_tar = sa_value + learning_rate * (sum_of_rewards - sa_value)
        agent.get_memory().write(StateActionGrid.of(s, a), value_tar)


class ExperienceListCreator:
    """Steps the environment online, firing updates as steps accumulate.

    Builds a fresh, local step ``Counter`` per episode (a deliberate
    simplification vs. Java's shared, stateful ``dependencies.stepCounter``
    -- see ch6-conversion-notes.md; ``tau`` is derived directly from
    ``len(experiences)``, matching Java's counter-based formula exactly).
    """

    def __init__(self, dependencies, memory_updater: MultiStepMemoryUpdater) -> None:
        self.dependencies = dependencies
        self.memory_updater = memory_updater

    @staticmethod
    def of(dependencies) -> "ExperienceListCreator":
        return ExperienceListCreator(dependencies, MultiStepMemoryUpdater.of(dependencies))

    def create_experiences(self, i: int) -> list[ExperienceGrid]:
        d = self.dependencies
        agent = d.agent
        environment = d.environment
        prob_random = d.calc_prob_random_action(i)
        learning_rate = d.calc_learning_rate(i)
        backup_horizon = d.backup_horizon()

        state = d.get_start_state()
        action = agent.choose_action(state, prob_random)
        experiences: list[ExperienceGrid] = []
        counter = Counter.of_max_count(d.trainer_parameters.n_steps_max)

        while True:
            sr = environment.step(state, action)
            state_after_step = sr.s_next
            action_next = agent.choose_action(state_after_step, prob_random)
            experiences.append(ExperienceGrid.of_sarsa(state, action, sr, action_next))

            tau = len(experiences) - 1 - backup_horizon
            if tau >= 0:
                self.memory_updater.update_agent_memory(tau, experiences, learning_rate)

            state, action = state_after_step, action_next
            is_terminal = sr.is_terminal
            counter.increase()
            if is_terminal or counter.is_exceeded():
                break
        return experiences


class TrainerStateActionControlDuringEpisode:
    def __init__(self, dependencies, recorder: RecorderProgressMeasures) -> None:
        self.dependencies = dependencies
        self.recorder = recorder

    @staticmethod
    def of(dependencies) -> "TrainerStateActionControlDuringEpisode":
        return TrainerStateActionControlDuringEpisode(dependencies, RecorderProgressMeasures.empty())

    def get_dependencies(self):
        return self.dependencies

    def get_recorder(self) -> RecorderProgressMeasures:
        return self.recorder

    def train(self) -> None:
        d = self.dependencies
        memory_updater = MultiStepMemoryUpdater.of(d)
        exp_list_creator = ExperienceListCreator.of(d)
        measure_extractor = ProgressMeasuresExtractorDuring.of(d)
        self.recorder.clear()
        for i in range(d.trainer_parameters.n_episodes):
            experiences = exp_list_creator.create_experiences(i)
            self._flush_remaining_updates(experiences, memory_updater, i)
            self.recorder.add(measure_extractor.get_progress_measures(experiences))

    def _flush_remaining_updates(self, experiences: list[ExperienceGrid],
                                  memory_updater: MultiStepMemoryUpdater, i: int) -> None:
        d = self.dependencies
        learning_rate = d.calc_learning_rate(i)
        n_experiences = len(experiences)
        backup_horizon = d.backup_horizon()
        step_where_updating_starts = max(0, n_experiences - backup_horizon)
        for tau in range(step_where_updating_starts, n_experiences):
            memory_updater.update_agent_memory(tau, experiences, learning_rate)
