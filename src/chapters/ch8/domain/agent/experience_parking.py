"""One step's experience for the differential-Sarsa update: state, action
taken, reward, the next state/action (already chosen on-policy), and the
running average-reward estimate AS OF BEFORE this step's own update is
applied. ``delta_reward()`` is the numerator of the differential-Sarsa TD
target.
"""
from __future__ import annotations

from dataclasses import dataclass

from src.chapters.ch8.domain.environment.action_parking import ActionParking
from src.chapters.ch8.domain.environment.state_parking import StateParking
from src.chapters.ch8.domain.environment.step_return_parking import StepReturnParking


@dataclass(frozen=True)
class ExperienceParking:
    state: StateParking
    action: ActionParking
    reward: float
    state_new: StateParking
    action_new: ActionParking
    reward_average: float
    is_park: bool
    is_departing: bool
    is_terminal: bool

    def delta_reward(self) -> float:
        return self.reward - self.reward_average

    @staticmethod
    def of(s: StateParking, a: ActionParking, sr: StepReturnParking,
           action_new: ActionParking, reward_average: float) -> "ExperienceParking":
        return ExperienceParking(
            state=s, action=a, reward=sr.reward, state_new=sr.state_new, action_new=action_new,
            reward_average=reward_average, is_park=sr.is_park, is_departing=sr.is_departing,
            is_terminal=sr.is_terminal)
