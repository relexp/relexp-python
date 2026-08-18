"""Random 5-digit node-naming function for lane_change tree nodes."""
from __future__ import annotations

import random

from src.chapters.ch13.domain.environment.experience import Experience


def rand_5_digit_lane(experience: Experience) -> str:
    return str(random.randrange(0, 99999))
