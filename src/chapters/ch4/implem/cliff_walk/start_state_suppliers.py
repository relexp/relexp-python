"""Cliff Walk start-state suppliers.

Java references (C:\\JavaCode\\relexp-java\\src\\main\\java\\chapters\\ch4\\implem\\cliff_walk\\
start_state_suppliers):
* StartStateSupplierCliffLowerLeft.java -- fixed (0,0); used directly by
  ``TestTrainerQLearningCliff``, NOT wired into the main runner.
* StartStateSupplierCliffXis0RandomY.java -- x=0, y uniformly random;
  WIRED into ``CliffRunnerFactory`` (the runner's actual supplier).
* StartStateSupplierCliffRandomNotTerminal.java -- rejection-sampled
  random (x,y), unused by runner/tests except by name in docs.

All three implement the structural ``StartStateSupplierGridI`` Protocol
(ch4-analysis.md section 4/10 -- Java's near-duplicate
``StartStateGridSupplierI`` is not given a second Python type).

``StartStateSupplierCliffXis0RandomY``/``StartStateSupplierCliffRandomNotTerminal``
sample via Java's ``RandUtil.getRandomIntNumber(minInclusive, maxExclusive)``
semantics, i.e. ``[minInclusive, maxExclusive)`` -- translated as
``random.randrange(min_inclusive, max_exclusive)`` with the SAME two
arguments Java passes (``yMinMax.getSecond() - 1`` as the exclusive upper
bound), not a naive ``random.randint(y_min, y_max - 1)`` (inclusive on
both ends), to avoid silently allowing an extra row Java never produces
(ch4-analysis.md section 6/10).
"""
from __future__ import annotations

import random

from src.chapters.ch4.implem.cliff_walk.core.environment_cliff import EnvironmentCliff
from src.core.gridrl.state_grid import StateGrid


class StartStateSupplierCliffLowerLeft:
    @staticmethod
    def create() -> "StartStateSupplierCliffLowerLeft":
        return StartStateSupplierCliffLowerLeft()

    def environment_name(self) -> str:
        return EnvironmentCliff.NAME

    def get_start_state(self) -> StateGrid:
        return StateGrid.of(0, 0)


class StartStateSupplierCliffXis0RandomY:
    def __init__(self, environment: EnvironmentCliff) -> None:
        self._environment = environment

    @staticmethod
    def of(environment: EnvironmentCliff) -> "StartStateSupplierCliffXis0RandomY":
        return StartStateSupplierCliffXis0RandomY(environment)

    def environment_name(self) -> str:
        return EnvironmentCliff.NAME

    def get_start_state(self) -> StateGrid:
        y_min, y_max = self._environment.informer().get_pos_y_min_max()
        y = random.randrange(y_min, y_max - 1)  # Java: getRandomIntNumber(y_min, y_max-1) -> [y_min, y_max-1)
        return StateGrid.of(0, y)


class StartStateSupplierCliffRandomNotTerminal:
    def __init__(self, environment: EnvironmentCliff) -> None:
        self._environment = environment

    @staticmethod
    def of(environment: EnvironmentCliff) -> "StartStateSupplierCliffRandomNotTerminal":
        return StartStateSupplierCliffRandomNotTerminal(environment)

    def environment_name(self) -> str:
        return EnvironmentCliff.NAME

    def get_start_state(self) -> StateGrid:
        informer = self._environment.informer()
        while True:
            x_min, x_max = informer.get_pos_x_min_max()
            y_min, y_max = informer.get_pos_y_min_max()
            x = random.randrange(x_min, x_max - 1)
            y = random.randrange(y_min, y_max - 1)
            state = StateGrid.of(x, y)
            if not informer.is_terminal(state):
                return state
