"""Static layout viewer for chapter 4's three grid scenarios -- no training.

Java reference: run.ch4.RunnerPlotterGridEnvironment
(C:\\JavaCode\\relexp-java\\src\\run\\java\\ch4\\RunnerPlotterGridEnvironment.java)

Java builds all three environments (Road, Cliff, Treasure, in that list
order) and plots ONE of them, selected by a static
``INDEX_ENVIRONMENT_TO_SHOW`` field (default ``2`` = Treasure). Per
ch4-test-notes.md, ``main`` accepts an ``environment`` name instead of a
list index (clearer for a keyword argument), defaulting to the SAME
environment Java shows by default ("Treasure").

python -m run.ch4.runner_plotter_grid_environment
"""
from __future__ import annotations

import matplotlib.pyplot as plt

from src.chapters.ch4.implem.blocked_road_lane.core.environment_road import EnvironmentRoad
from src.chapters.ch4.implem.blocked_road_lane.factory.factory_environment_parameters_road import (
    produce_road_fixed_fail_reward,
)
from src.chapters.ch4.implem.cliff_walk.core.environment_cliff import EnvironmentCliff
from src.chapters.ch4.implem.cliff_walk.factory.factory_environment_parameters_cliff import (
    produce as produce_cliff_parameters,
)
from src.chapters.ch4.implem.treasure.core.environment_treasure import EnvironmentTreasure
from src.chapters.ch4.implem.treasure.factory.environment_parameters_treasure_factory import (
    produce as produce_treasure_parameters,
)
from src.chapters.ch4.plotting.grid_environment_plotter import GridEnvironmentPlotter

DEFAULT_ENVIRONMENT = "Treasure"  # Java: INDEX_ENVIRONMENT_TO_SHOW=2 in list order [Road, Cliff, Treasure]

_ENVIRONMENT_FACTORIES = {
    "Road": lambda: EnvironmentRoad.of(produce_road_fixed_fail_reward()),
    "Cliff": lambda: EnvironmentCliff.of(produce_cliff_parameters()),
    "Treasure": lambda: EnvironmentTreasure.of(produce_treasure_parameters()),
}


def main(environment: str = DEFAULT_ENVIRONMENT, show: bool = True) -> plt.Axes:
    env = _ENVIRONMENT_FACTORIES[environment]()
    plotter = GridEnvironmentPlotter.of(env)
    ax = plotter.plot()
    ax.set_title(environment)

    if show:
        plt.show()

    return ax


if __name__ == "__main__":
    main()
