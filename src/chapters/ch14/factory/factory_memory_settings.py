"""Shipped ``MemorySettings`` presets. ``for_running()`` uses a higher
learning rate and coarser/fewer kernels than ``for_test()``.
"""
from __future__ import annotations

import dataclasses

from src.chapters.ch14.domain.settings.memory_settings import MemorySettings


def for_test() -> MemorySettings:
    return MemorySettings(learning_rate=0.1, n_kernels_per_dimension=15, rel_sigma=0.75, n_epochs=1)


def for_running() -> MemorySettings:
    return dataclasses.replace(for_test(), learning_rate=0.5, n_kernels_per_dimension=10)
