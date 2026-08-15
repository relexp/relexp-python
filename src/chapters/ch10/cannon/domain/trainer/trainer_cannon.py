"""Trains a cannon agent with the continuous-action policy-gradient rule,
a moving-average return baseline, a decaying learning rate, and gradient
clipping.

Critical ordering, preserved exactly from the Java source: grad-log and
mean/std recorded/used for an episode are the PRE-update values; the
baseline-subtracted return (``G(t) - base``) drives both the recorded
measure and the memory update; and the baseline ``base`` is updated AFTER
the policy-memory update, using the pre-update ``return_at_t - base`` and
the SAME per-episode decayed learning rate as the policy update.
"""
from __future__ import annotations

from dataclasses import dataclass

from src.chapters.ch10.cannon.domain.trainer.episode_generator_cannon import EpisodeGeneratorCannon
from src.chapters.ch10.cannon.domain.trainer.experience_cannon import ExperienceCannon
from src.chapters.ch10.cannon.domain.trainer.recorder_cannon import RecorderCannon
from src.chapters.ch10.cannon.domain.trainer.trainer_dependencies_cannon import (
    TrainerDependenciesCannon,
)


@dataclass
class TrainerCannon:
    dependencies: TrainerDependenciesCannon
    recorder: RecorderCannon

    @staticmethod
    def of(dependencies: TrainerDependenciesCannon) -> "TrainerCannon":
        return TrainerCannon(dependencies, RecorderCannon.empty())

    def train(self) -> None:
        d = self.dependencies
        generator = EpisodeGeneratorCannon.of(d)
        self.recorder.clear()
        base = 0.0
        for i in range(d.n_episodes()):
            experiences = generator.generate()
            for t, exp in enumerate(experiences):
                return_at_t = self._get_return_at_time(experiences, t)
                lr = d.learning_rate(i)
                grad_log = d.calc_grad_log(exp.action)

                self.recorder.add_recording(return_at_t - base, base, exp, grad_log, d.mean_and_std())

                d.update_agent_memory(lr, return_at_t - base, grad_log)
                base = base + lr * (return_at_t - base)

    @staticmethod
    def _get_return_at_time(experiences: list[ExperienceCannon], t: int) -> float:
        if t != 0:
            raise ValueError("calculateReturnAtT only works for t=0")
        return experiences[t].step_return.reward
