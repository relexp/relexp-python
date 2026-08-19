"""Evaluation-only loop (no fitting, no replay-buffer writes): for each
trial, a fresh random start state, then plan/step/record until the step
budget is exhausted or the episode ends. No animation/socket streaming
(out of scope, see ch14-conversion-notes.md).
"""
from __future__ import annotations

from src.core.gadget.cond.counter import Counter
from src.chapters.ch14.plotting.measures_comb_lp import MeasuresCombLP
from src.chapters.ch14.plotting.recorder import Recorder


class ExecutorPong:
    def __init__(self, dependencies, planner, recorder: Recorder):
        self.dependencies = dependencies
        self.planner = planner
        self.recorder = recorder

    @staticmethod
    def of(dependencies, planner) -> "ExecutorPong":
        return ExecutorPong(dependencies, planner, Recorder.empty())

    def execute(self, n_trials: int, max_steps_per_episode: int) -> None:
        d = self.dependencies
        epis_counter = Counter.of_max_count(n_trials)
        step_counter = Counter.of_max_count(max_steps_per_episode)
        while epis_counter.is_not_exceeded():
            measures = MeasuresCombLP.empty()
            s = d.get_start_state()
            is_terminal = False
            step_counter.reset()
            while step_counter.is_not_exceeded() and not is_terminal:
                current_state = s
                plan_res = self.planner.plan(lambda: current_state, d.long_memory)
                sr = d.step(s, plan_res)
                is_terminal = sr.is_terminal
                step_counter.increase()
                measures.add_reward(sr.reward)
                s = sr.state_new
            self.recorder.add(measures)
            epis_counter.increase()
