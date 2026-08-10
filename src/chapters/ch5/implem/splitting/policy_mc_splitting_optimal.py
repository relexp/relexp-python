"""Wraps chapter 3's ``SplittingPathPolicyOptimal`` for chapter 5's
Monte Carlo domain, converting state/action types through
``SplittingPathAdapter``.
"""
from __future__ import annotations

from dataclasses import dataclass

from src.chapters.ch3.implem.environment_parameters_splitting import EnvironmentParametersSplitting
from src.chapters.ch3.policies.splitting_path_policy import SplittingPathPolicyOptimal
from src.chapters.ch5.implem.splitting.action_splitting_mc import ActionSplittingMc
from src.chapters.ch5.implem.splitting.splitting_path_adapter import get_state_grid
from src.chapters.ch5.implem.splitting.state_splitting_mc import StateSplittingMc


@dataclass
class PolicyMcSplittingOptimal:
    policy: SplittingPathPolicyOptimal

    @staticmethod
    def create(parameters: EnvironmentParametersSplitting) -> "PolicyMcSplittingOptimal":
        return PolicyMcSplittingOptimal(SplittingPathPolicyOptimal.of(parameters))

    def choose_action(self, state: StateSplittingMc) -> ActionSplittingMc:
        action = self.policy.choose_action(get_state_grid(state))
        return ActionSplittingMc.of(action)
