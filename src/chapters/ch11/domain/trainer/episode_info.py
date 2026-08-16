"""A read-only view over one episode's experience list: rewards, forces,
accelerations, speeds, positions, and time axis, for both training
(n-step target generation) and plotting.
"""
from __future__ import annotations

from dataclasses import dataclass

from src.chapters.ch11.domain.environment.environment_lunar import EnvironmentLunar
from src.chapters.ch11.domain.environment.lunar_parameters import LunarParameters
from src.chapters.ch11.domain.environment.state_lunar import StateLunar
from src.chapters.ch11.domain.trainer.experience_lunar import ExperienceLunar


@dataclass
class EpisodeInfo:
    experiences: list[ExperienceLunar]

    @staticmethod
    def of(experiences: list[ExperienceLunar]) -> "EpisodeInfo":
        return EpisodeInfo(experiences)

    def start_experience(self) -> ExperienceLunar:
        if self.n_steps() == 0:
            raise ValueError("No experiences in episode.")
        return self.experiences[0]

    def end_experience(self) -> ExperienceLunar:
        return self.experiences[self.n_steps() - 1]

    def rewards(self) -> list[float]:
        return [e.reward() for e in self.experiences]

    def sum_rewards(self) -> float:
        return sum(self.rewards())

    def n_steps(self) -> int:
        return len(self.experiences)

    def forces(self, ep: LunarParameters) -> list[float]:
        return [ep.clipped_force(e.action) for e in self.experiences]

    def accelerations(self, env: EnvironmentLunar) -> list[float]:
        return [env.acceleration(e.action) for e in self.experiences]

    def speeds(self) -> list[float]:
        return [e.state.spd for e in self.experiences]

    def positions(self) -> list[float]:
        return [e.state.y for e in self.experiences]

    def times(self, dt: float) -> list[float]:
        return [i * dt for i in range(self.n_steps())]

    def experience_at_time(self, time_step: int) -> ExperienceLunar:
        return self.experiences[time_step]

    def reward_at_time(self, time_step: int) -> float:
        return self.experiences[time_step].reward()

    def state_new_at_time(self, time_step: int) -> StateLunar:
        return self.experiences[time_step].state_new()

    def actions_applied(self) -> list[float]:
        return [e.action for e in self.experiences]
