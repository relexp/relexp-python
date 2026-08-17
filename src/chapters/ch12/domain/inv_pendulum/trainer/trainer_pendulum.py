"""The main DQN training loop.

The per-step ordering below is the single most important behavioral
detail in this chapter: choose action -> step env -> sample a mini-batch
from the replay buffer AS IT STOOD BEFORE this step's experience -> compute
targets -> fit the agent ONLY IF that mini-batch is already full-size ->
only THEN add this step's own experience to the buffer, maybe evict.
Do not reorder this (the mini-batch used to fit at step *t* never
includes step *t*'s own just-taken transition).
"""
from __future__ import annotations

from dataclasses import dataclass, field

from src.chapters.ch12.domain.inv_pendulum.trainer.experience_pendulum import ExperiencePendulum
from src.chapters.ch12.domain.inv_pendulum.trainer.replay_buffer import ReplayBuffer
from src.chapters.ch12.domain.inv_pendulum.trainer.target_calculator import TargetCalculator
from src.chapters.ch12.domain.inv_pendulum.trainer.trainer_dependencies_pendulum import TrainerDependencies
from src.chapters.ch12.plotting.recorder_trainer_pendulum import RecorderTrainerPendulum


@dataclass
class TrainerPendulum:
    dependencies: TrainerDependencies
    recorder: RecorderTrainerPendulum = field(default_factory=RecorderTrainerPendulum.empty)

    @staticmethod
    def of(dependencies: TrainerDependencies) -> "TrainerPendulum":
        return TrainerPendulum(dependencies, RecorderTrainerPendulum.empty())

    def train(self) -> None:
        d = self.dependencies
        replay_buffer = ReplayBuffer.of(d)
        target_calculator = TargetCalculator.of(d)
        for ei in range(d.get_nof_episodes()):
            s = d.start_state_supplier.get_start_state()
            term_state = False
            prob_random = d.prob_random(ei)
            reward_accum = 0.0
            lr = d.mini_batch_dependant_learning_rate(ei)
            while not term_state:
                a = d.choose_action(s, prob_random)
                sr = d.step(s, a)
                mini_batch = replay_buffer.sample_mini_batch()
                targets = target_calculator.calculate_targets(mini_batch)
                d.fit_agent_memory(mini_batch, lr, targets)
                exp = ExperiencePendulum.of(s, a, sr)
                replay_buffer.add(exp)
                replay_buffer.maybe_delete_old_experience()
                s = sr.state_new
                reward_accum += sr.reward
                term_state = sr.is_terminal
            self.recorder.add_record(ei, reward_accum, s, d)
            d.maybe_copy_to_target_network(ei)
