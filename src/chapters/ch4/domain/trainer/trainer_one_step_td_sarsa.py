"""One-step TD (Sarsa) episode trainer.

On-policy: the next action is chosen before building each experience and
carried forward as the current action for the next step. Unlike the
Q-Learning trainer, ``.of`` does not validate environment-name agreement.
"""
from __future__ import annotations

from src.core.gridrl.experience_grid import ExperienceGrid
from src.core.gridrl.trainer_grid_dependencies import TrainerGridDependencies
from src.core.plotting_rl.progress_plotting.recorder_progress_measures import (
    RecorderProgressMeasures,
)


class TrainerOneStepTdSarsa:
    def __init__(self, dependencies: TrainerGridDependencies,
                 recorder: RecorderProgressMeasures) -> None:
        self.dependencies = dependencies
        self.recorder = recorder

    @staticmethod
    def of(dependencies: TrainerGridDependencies) -> "TrainerOneStepTdSarsa":
        return TrainerOneStepTdSarsa(dependencies, RecorderProgressMeasures.empty())

    def get_recorder(self) -> RecorderProgressMeasures:
        return self.recorder

    def get_dependencies(self) -> TrainerGridDependencies:
        return self.dependencies

    def train(self) -> None:
        d = self.dependencies
        self.recorder.clear()
        for ei in range(d.get_nof_episodes()):
            s = d.get_start_state()
            a = d.choose_action(s, ei)
            d.reset_before_episode()
            while d.not_terminal_state_and_not_too_many_steps(s):
                sr = d.take_action(s, a)
                a_next = d.choose_action(sr.s_next, ei)
                e = ExperienceGrid.of_sarsa(s, a, sr, a_next)
                d.update_agent_memory_from_experience(e, ei)
                s = sr.s_next
                a = a_next
                d.increase_step_counter()
                d.save_experience_for_recording(e)
            self.recorder.add(d.get_progress_measures())
