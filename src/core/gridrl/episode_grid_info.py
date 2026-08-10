"""Summarizes one episode's accumulated experiences.

Java reference: core.gridrl.EpisodeGridInfo
(C:\\JavaCode\\relexp-java\\src\\main\\java\\core\\gridrl\\EpisodeGridInfo.java)

    of(experiences)
    nExperiences() = experiences.size()
    rewards()      = experiences.stream().map(Experience::reward).toList()
    sumRewards()   = ListUtil.sumList(rewards())
    nSteps()       = experiences.size()   // same as nExperiences()

A tiny helper used internally by ``ProgressMeasuresExtractorGrid`` to
build one ``ProgressMeasures`` from an episode's experience buffer.
"""
from __future__ import annotations

from dataclasses import dataclass

from src.core.gridrl.experience_grid import ExperienceGrid


@dataclass(frozen=True)
class EpisodeGridInfo:
    experiences: list[ExperienceGrid]

    @staticmethod
    def of(experiences: list[ExperienceGrid]) -> "EpisodeGridInfo":
        return EpisodeGridInfo(experiences)

    def n_experiences(self) -> int:
        return len(self.experiences)

    def rewards(self) -> list[float]:
        return [e.reward() for e in self.experiences]

    def sum_rewards(self) -> float:
        return sum(self.rewards())

    def n_steps(self) -> int:
        return len(self.experiences)
