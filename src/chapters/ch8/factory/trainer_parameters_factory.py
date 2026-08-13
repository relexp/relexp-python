"""Constants and ``for_running()`` builder for ``TrainerParametersParking``.
No lightweight ``for_test()`` counterpart exists (matching Java) -- every
test needing trainer parameters uses ``for_running()`` directly. Of the
three schedules, only the average-reward learning rate actually decays
(10x); the action-value learning rate and exploration probability are
both constant (``start == end``) at book scale.
"""
from __future__ import annotations

from src.chapters.ch8.domain.trainer.trainer_parameters_parking import TrainerParametersParking

PROB_RAND_ACTION = 0.3
LR_AV = 0.01
LR_AVGREWARD_START = 0.01
LR_AVGREWARD_END = 0.001


def for_running() -> TrainerParametersParking:
    return TrainerParametersParking(
        learning_rate_action_value_start_end=(LR_AV, LR_AV),
        learning_rate_reward_average_start_end=(LR_AVGREWARD_START, LR_AVGREWARD_END),
        prob_random_action_start_end=(PROB_RAND_ACTION, PROB_RAND_ACTION))
