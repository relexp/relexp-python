"""One step's n-step bootstrapped target/advantage/TD-error, computed by
``MultiStepResultsGenerator``.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

from src.chapters.ch11.domain.environment.state_lunar import StateLunar
from src.chapters.ch11.domain.environment.step_return_lunar import StepReturnLunar


@dataclass(frozen=True)
class MultiStepResult:
    step_return: StepReturnLunar
    state: StateLunar  # initial state
    action: float  # action taken
    sum_rewards: float
    state_future: Optional[StateLunar]  # None if outside the n-step horizon
    value_target: float
    advantage: float
    td_error: float

    def is_state_future_terminal_or_not_present(self) -> bool:
        return self.state_future is None
