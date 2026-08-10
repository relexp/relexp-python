"""One-step TD (Q-Learning) episode trainer.

Java reference: chapters.ch4.domain.trainer.TrainerOneStepTdQLearning
(C:\\JavaCode\\relexp-java\\src\\main\\java\\chapters\\ch4\\domain\\trainer\\TrainerOneStepTdQLearning.java)

Per-episode loop (ch4-analysis.md section 6):

    s = start_state; d.reset_before_episode()
    while not_terminal_and_not_too_many_steps(s):
        action = d.choose_action(s, ei)              # BEFORE stepping
        sr = d.take_action(s, action)
        e = ExperienceGrid.of_sars(s, action, sr)     # no action_next
        d.update_agent_memory_from_experience(e, ei)  # fit IMMEDIATELY (online)
        s = sr.s_next
        d.increase_step_counter()
        d.save_experience_for_recording(e)
    recorder.add(d.get_progress_measures())           # once per episode, at the END

Animation is dropped entirely per CLAUDE.md ("Animations are not
required") -- ``train()`` takes no arguments (Java's
``train(AnimationGridI animation)`` thread a no-op ``AnimationDummy``
through every non-animated code path anyway, so nothing observable is
lost). ``.of(...)`` validates that the agent/trainer-parameters/
start-state-supplier all reference the environment's name
(``dependencies.is_correct_environment_names_for_parameters()``), raising
``ValueError`` if not -- this check is the one Sarsa's ``.of`` does NOT
have (see ``trainer_one_step_td_sarsa.py``'s docstring; a genuine,
verified Java asymmetry, preserved as-is).
"""
from __future__ import annotations

from src.core.gridrl.experience_grid import ExperienceGrid
from src.core.gridrl.trainer_grid_dependencies import TrainerGridDependencies
from src.core.plotting_rl.progress_plotting.recorder_progress_measures import (
    RecorderProgressMeasures,
)


class TrainerOneStepTdQLearning:
    def __init__(self, dependencies: TrainerGridDependencies,
                 recorder: RecorderProgressMeasures) -> None:
        self.dependencies = dependencies
        self.recorder = recorder

    @staticmethod
    def of(dependencies: TrainerGridDependencies) -> "TrainerOneStepTdQLearning":
        if not dependencies.is_correct_environment_names_for_parameters():
            raise ValueError("Non correct dependencies")
        return TrainerOneStepTdQLearning(dependencies, RecorderProgressMeasures.empty())

    def get_recorder(self) -> RecorderProgressMeasures:
        return self.recorder

    def get_dependencies(self) -> TrainerGridDependencies:
        return self.dependencies

    def train(self) -> None:
        d = self.dependencies
        self.recorder.clear()
        for ei in range(d.get_nof_episodes()):
            s = d.get_start_state()
            d.reset_before_episode()
            while d.not_terminal_state_and_not_too_many_steps(s):
                action = d.choose_action(s, ei)
                sr = d.take_action(s, action)
                e = ExperienceGrid.of_sars(s, action, sr)
                d.update_agent_memory_from_experience(e, ei)
                s = sr.s_next
                d.increase_step_counter()
                d.save_experience_for_recording(e)
            self.recorder.add(d.get_progress_measures())
