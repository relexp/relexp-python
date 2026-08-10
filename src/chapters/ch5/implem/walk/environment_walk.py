"""Chapter 5's 1-D random-walk environment: clips position by +/-1 per
action, with an absorbing fail at ``x_min`` (reward -1) and an absorbing
terminal success at ``x_max`` (reward +1); every other transition has
zero reward.
"""
from __future__ import annotations

from dataclasses import dataclass

from src.chapters.ch5.domain.environment.environment_mc import StepReturnMc
from src.chapters.ch5.implem.walk.action_walk import ActionWalk
from src.chapters.ch5.implem.walk.random_walk_parameters import RandomWalkParameters
from src.chapters.ch5.implem.walk.state_walk import StateWalk
from src.core.util.math_util import clip

NAME = "walk"
NON_TERM_REWARD = 0.0


@dataclass
class EnvironmentWalk:
    parameters: RandomWalkParameters

    @staticmethod
    def of(parameters: RandomWalkParameters) -> "EnvironmentWalk":
        return EnvironmentWalk(parameters)

    def name(self) -> str:
        return NAME

    def step(self, state: StateWalk, action: ActionWalk) -> StepReturnMc:
        x_next = int(clip(state.x + action.delta_x, self.parameters.x_min, self.parameters.x_max))
        state_next = StateWalk.of(x_next)
        is_fail = self.parameters.is_fail(state_next)
        is_terminal = self.parameters.is_terminal_non_fail(state_next) or is_fail
        reward = self.parameters.reward_at_terminal_pos(state_next) if is_terminal else NON_TERM_REWARD
        return StepReturnMc.of(s_next=state_next, is_fail=is_fail, is_terminal=is_terminal, reward=reward)
