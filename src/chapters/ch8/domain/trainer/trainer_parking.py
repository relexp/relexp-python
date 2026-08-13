"""The chapter's central average-reward training loop: differential
semi-gradient Sarsa over a continuing (non-episodic) parking task.

Five sequencing rules preserved exactly from the Java source (each easy
to get backwards, and each invisible to an end-to-end policy-table test):

1. the on-policy next action ``a_new`` is chosen using the SAME
   ``prob_random(t)`` computed for the CURRENT step ``t`` -- not a freshly
   recomputed ``prob_random(t+1)`` for the new state;
2. ``ExperienceParking.reward_average`` is read from ``stats`` BEFORE this
   step's own ``stats.update(...)`` is applied, while the RECORDED
   ``MeasuresParkingTraining.reward_average`` is read AFTER it;
3. the average-reward update uses ``fit_memory``'s UNCLIPPED return value
   (``td_error``), never the clipped delta actually written to memory;
4. loop termination checks the PRE-transition state's step count (via
   ``EnvironmentParking.step``'s internal use of ``is_max_steps_exceeded``),
   so the terminal step still executes fully -- a run performs
   ``max_steps + 1`` total steps, not ``max_steps``. This is implemented
   as a ``while True`` loop that always runs at least once and checks the
   just-computed ``StepReturnParking.is_terminal`` at the end, mirroring
   Java's do-while.
"""
from __future__ import annotations

from dataclasses import dataclass

from src.chapters.ch8.domain.agent.experience_parking import ExperienceParking
from src.chapters.ch8.domain.trainer.trainer_dependencies_parking import TrainerDependenciesParking
from src.chapters.ch8.domain.trainer.training_stats import TrainingStats
from src.chapters.ch8.plotting.measures_parking_training import MeasuresParkingTraining
from src.chapters.ch8.plotting.recorder_trainer_parking import RecorderTrainerParking


@dataclass
class TrainerParking:
    dependencies: TrainerDependenciesParking
    recorder: RecorderTrainerParking

    @staticmethod
    def of(dependencies: TrainerDependenciesParking) -> "TrainerParking":
        return TrainerParking(dependencies, RecorderTrainerParking.empty())

    def train(self) -> None:
        d = self.dependencies
        s = d.start_state_supplier()
        a = d.agent.choose_action(s, d.prob_random(s.n_steps))
        stats = TrainingStats.empty()

        while True:
            t = s.n_steps  # nof steps taken so far, from the PRE-transition state
            prob_random = d.prob_random(t)
            lr = d.learning_rate(t)
            sr = d.environment.step(s, a)
            state_new = sr.state_new
            a_new = d.agent.choose_action(state_new, prob_random)  # SAME prob_random(t)
            exp = ExperienceParking.of(s, a, sr, a_new, stats.reward_average())
            td_error = d.agent.fit_memory(exp, lr)  # unclipped
            s = state_new
            a = a_new
            dar = d.learning_rate_avg_reward(t) * td_error
            stats.update(sr.reward, dar, s.n_occupied)
            self.recorder.add(MeasuresParkingTraining(
                step=s.n_steps, sum_rewards=stats.reward_sum(),
                reward_average=stats.reward_average(), n_occup_avg=stats.mean_n_occup()))
            if sr.is_terminal:
                break
