"""Shipped ``TrainerSettings`` presets. ``gamma=1.0`` in every preset --
no actual discounting happens anywhere in this chapter's training or
rollouts, but ``gamma`` is still wired through generically rather than
hard-coded, since it is a real, exposed parameter.
"""
from __future__ import annotations

from src.chapters.ch14.domain.settings.trainer_settings import TrainerSettings


def for_test() -> TrainerSettings:
    return TrainerSettings(
        size_mini_batch=10,
        n_fits=1,
        max_size_replay_buffer=1000,
        max_episodes=1000,
        max_steps_per_episode=100,
        gamma=1.0,
        is_show_logging=False,
    )


def for_test_long_mem_fit() -> TrainerSettings:
    return TrainerSettings(
        size_mini_batch=50,
        n_fits=10,
        max_size_replay_buffer=1000,
        max_episodes=300,
        max_steps_per_episode=3,
        gamma=1.0,
        is_show_logging=False,
    )


def for_running() -> TrainerSettings:
    return TrainerSettings(
        size_mini_batch=50,
        n_fits=10,
        max_size_replay_buffer=3000,
        max_episodes=500,
        max_steps_per_episode=3,
        gamma=1.0,
        is_show_logging=False,
    )
