"""Dict-backed (state, action) -> value memory for the dice MC
evaluation.

An unwritten read returns
``NormalSampler(DEFAULT_VALUE_MEAN, DEFAULT_VALUE_STD).generate_sample()``
-- since ``DEFAULT_VALUE_STD`` is 0.0 this is deterministically 4.0 (an
optimistic-initialization default dressed up as a sampler), preserved
literally rather than simplified to a plain constant since a later
variant could give it genuine variance.
"""
from __future__ import annotations

from dataclasses import dataclass, field

from src.chapters.ch5.implem.dice.action_dice import ActionDice
from src.chapters.ch5.implem.dice.state_dice import StateDice
from src.core.gadget.normal_distribution.normal_sampler import NormalSampler

DEFAULT_VALUE_MEAN = 4.0
DEFAULT_VALUE_STD = 0.0


@dataclass
class StateActionMemoryDice:
    _state_action_value_map: dict[tuple[StateDice, ActionDice], float] = field(default_factory=dict)
    _sampler: NormalSampler = field(
        default_factory=lambda: NormalSampler(DEFAULT_VALUE_MEAN, DEFAULT_VALUE_STD)
    )

    @staticmethod
    def create() -> "StateActionMemoryDice":
        return StateActionMemoryDice()

    def read(self, state: StateDice, action: ActionDice) -> float:
        key = (state, action)
        if key in self._state_action_value_map:
            return self._state_action_value_map[key]
        return self._sampler.generate_sample()

    def write(self, state: StateDice, action: ActionDice, value: float) -> None:
        self._state_action_value_map[(state, action)] = value

    def is_empty(self) -> bool:
        return len(self._state_action_value_map) == 0

    def is_present(self, state: StateDice, action: ActionDice) -> bool:
        return (state, action) in self._state_action_value_map

    def size(self) -> int:
        return len(self._state_action_value_map)
