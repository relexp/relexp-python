"""The main training loop: for each episode, plan, take one real
environment step with the planner's first chosen action, fit the long
memory from the replay buffer, then record the just-taken experience.

Step ordering within one environment step is load-bearing: plan -> step
-> fit-from-buffer (using the buffer as it stood BEFORE this step's
experience is added) -> maybe-evict-old -> add-new-experience -> advance
state. The mini-batch used to fit a given step never contains the
experience generated that same step. ``fit`` is called ``n_fits``
INDEPENDENT times per environment step (several mini-batch samples/fits,
not one).
"""
from __future__ import annotations

from src.chapters.ch14.domain.trainer.trainer_dependencies import TrainerDependencies
from src.chapters.ch14.plotting.measures_comb_lp import MeasuresCombLP
from src.chapters.ch14.plotting.recorder import Recorder


class Trainer:
    def __init__(self, dependencies: TrainerDependencies, recorder: Recorder):
        self.dependencies = dependencies
        self.recorder = recorder

    @staticmethod
    def of(dependencies: TrainerDependencies) -> "Trainer":
        return Trainer(dependencies, Recorder.empty())

    def train(self) -> None:
        d = self.dependencies
        d.validate()
        d.epis_counter.reset()
        while d.epis_counter.is_not_exceeded():
            measures = MeasuresCombLP.empty()
            s = d.get_start_state()
            is_terminal = False
            d.step_counter.reset()
            while d.step_counter.is_not_exceeded() and not is_terminal:
                plan_res = d.plan(s)
                sr = d.step(s, plan_res)
                self._fit_memory_from_replay_buffer()
                d.maybe_delete_old_experience()
                d.add_experience(s, plan_res, sr)
                s = sr.state_new
                is_terminal = sr.is_terminal
                d.step_counter.increase()
                measures.add_reward(sr.reward)
            self.recorder.add(measures)
            d.epis_counter.increase()

    def _fit_memory_from_replay_buffer(self) -> None:
        d = self.dependencies
        for _ in range(d.trainer_settings.n_fits):
            mb = d.sample_mini_batch()
            if mb:
                d.fit_long_memory(mb)

    def time_in_seconds_as_string(self) -> str:
        return self.dependencies.timer.time_in_seconds_as_string()

    def reset_timer(self) -> None:
        self.dependencies.timer.reset()
