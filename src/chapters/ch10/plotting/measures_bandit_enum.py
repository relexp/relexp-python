"""Which ``MeasuresBandit`` field a plot reads, with its axis description.

DEVIATION FROM JAVA: Java's ``MeasuresBanditEnum.GRADLOGRIGHT`` maps
``1 - gradLogRight``, which looks like a copy-paste artifact from the
adjacent ``PROBRIGHT`` entry (a gradient value and its action-complement
do not sum to 1 the way two complementary probabilities do). GRADLOGRIGHT
here reads ``grad_log_right`` directly instead. PROBRIGHT's ``1 -
prob_right`` transform IS kept, since it is a meaningful re-derivation of
prob-left from prob-right.
"""
from __future__ import annotations

from enum import Enum


class MeasuresBanditEnum(Enum):
    SUMREWARDS = ("Return", lambda m: m.sum_rewards)
    PROBLEFT = ("Probability left", lambda m: m.prob_left)
    PROBRIGHT = ("Probability right", lambda m: 1 - m.prob_right)
    GRADLOGLEFT = ("Grad. log left", lambda m: m.grad_log_left)
    GRADLOGRIGHT = ("Grad. log right", lambda m: m.grad_log_right)

    def __init__(self, description: str, map_function) -> None:
        self.description = description
        self.map_function = map_function
