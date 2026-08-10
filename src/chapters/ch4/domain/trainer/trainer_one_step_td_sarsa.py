"""One-step TD (Sarsa) episode trainer.

Java reference: chapters.ch4.domain.trainer.TrainerOneStepTdSarsa
(C:\\JavaCode\\relexp-java\\src\\main\\java\\chapters\\ch4\\domain\\trainer\\TrainerOneStepTdSarsa.java)

Per-episode loop (ch4-analysis.md section 6) -- the DEFINING difference
from Q-Learning's loop (``trainer_one_step_td_q_learning.py``):

    s = start_state
    a = d.choose_action(s, ei)                  # chosen ONCE, BEFORE the loop
    d.reset_before_episode()
    while not_terminal_and_not_too_many_steps(s):
        sr = d.take_action(s, a)
        a_next = d.choose_action(sr.s_next, ei)      # chosen BEFORE building the experience
        e = ExperienceGrid.of_sarsa(s, a, sr, a_next)
        d.update_agent_memory_from_experience(e, ei)
        s = sr.s_next
        a = a_next                                    # carried forward as the NEXT current action
        d.increase_step_counter()
        d.save_experience_for_recording(e)
    recorder.add(d.get_progress_measures())

Unlike ``TrainerOneStepTdQLearning.of``, ``TrainerOneStepTdSarsa.of`` does
NOT validate that the dependencies' environment names agree -- a genuine,
verified Java asymmetry (ch4-analysis.md section 6), preserved exactly
rather than "fixed" to add a matching check.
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
