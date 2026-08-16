"""Converts between ``StateLunar`` and the RBF kernel input/center
representation. Input order is position (``y``) then speed (``spd``) --
both actor and critic kernel grids are built from the same order, and a
mismatch here would silently desync the two memories.
"""
from __future__ import annotations

from src.chapters.ch11.domain.environment.state_lunar import StateLunar
from src.core.nextlevelrl.radial_basis.kernel import Kernel


def as_input(state: StateLunar) -> list[float]:
    return [state.y, state.spd]


def as_y_pos(kernel: Kernel) -> float:
    return kernel.center_coordinates[0]


def as_spd(kernel: Kernel) -> float:
    return kernel.center_coordinates[1]
