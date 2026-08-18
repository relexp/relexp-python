"""Random 3-digit node-naming function for jumper tree nodes -- Graphviz
node IDs are built directly from these names, so they must stay
unique-ish (collision risk is nonzero but negligible at this chapter's
iteration counts).
"""
from __future__ import annotations

import random

from src.chapters.ch13.domain.environment.experience import Experience


def rand_3_digit_climber(experience: Experience) -> str:
    return str(random.randrange(0, 999))
