"""Chapter-3 start-state suppliers.

Java reference:
chapters.ch3.implem.splitting_path_problem.StartStateSupplierGridRandomSplitting,
StartStateSupplierGridMostLeftSplitting
(C:\\JavaCode\\relexp-java\\src\\main\\java\\chapters\\ch3\\implem\\splitting_path_problem\\
 StartStateSupplierGridRandomSplitting.java, StartStateSupplierGridMostLeftSplitting.java)

Both implement ``core.gridrl.StartStateSupplierGridI``.

* ``StartStateSupplierGridRandomSplitting`` -- the supplier actually wired
  into the runner (via ``EvaluatorDependenciesFactory``). Picks uniformly
  at random from ALL valid non-wall states (``InformerSplitting.get_all_states()``,
  i.e. ``states_except_split`` union the split state itself). Matches
  Java's behavior of rebuilding the parameters/informer fresh on every
  call rather than caching them -- kept as a literal translation per
  ch3-analysis.md section 10 ("a Python translator may reasonably
  simplify this... but should note the deviation"; here it is preserved
  rather than simplified, since it doesn't change observable RL behavior
  either way and keeps this file trivially comparable to the Java
  source).
* ``StartStateSupplierGridMostLeftSplitting`` -- always returns the fixed
  state (0,1). NOT wired into the runner (Java comment: "will not work,
  only fitted from start state") -- kept as a documented, unused
  alternative.
"""
from __future__ import annotations

import random

from src.chapters.ch3.implem.informer_splitting import InformerSplitting
from src.core.gridrl.state_grid import StateGrid


class StartStateSupplierGridMostLeftSplitting:
    @staticmethod
    def create() -> "StartStateSupplierGridMostLeftSplitting":
        return StartStateSupplierGridMostLeftSplitting()

    def environment_name(self) -> str:
        return "SplittingPath"

    def get_start_state(self) -> StateGrid:
        return StateGrid.of(0, 1)


class StartStateSupplierGridRandomSplitting:
    @staticmethod
    def create() -> "StartStateSupplierGridRandomSplitting":
        return StartStateSupplierGridRandomSplitting()

    def environment_name(self) -> str:
        return "SplittingPath"

    def get_start_state(self) -> StateGrid:
        # Local import avoids a module-load cycle between factory.* and
        # implem.* (mirrors Java's own per-call
        # EnvironmentParametersSplittingFactory.produce() rebuild).
        from src.chapters.ch3.factory.environment_parameters_splitting_factory import (
            produce,
        )

        parameters = produce()
        informer = InformerSplitting.create(parameters)
        return random.choice(list(informer.get_all_states()))
