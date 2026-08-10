"""Tabular dict-backed (state, action) -> value memory for a grid agent.

Java reference: core.gridrl.StateActionMemoryGrid
(C:\\JavaCode\\relexp-java\\src\\main\\java\\core\\gridrl\\StateActionMemoryGrid.java)

    read(sa)   -> mapValue.getOrDefault(sa, agentParameters.defaultValueStateAction())
    fit(sa, valueTar, learningRate):
        tdMax = agentParameters.tdMax(); require tdMax > 0
        valOld = read(sa)
        err = clip(valueTar - valOld, -tdMax, tdMax)   # clipped BEFORE the lr update
        write(sa, valOld + learningRate * err)
        return err

TD-error clipping happens here, inside ``fit`` -- not in the agent or the
trainer (ch4-analysis.md section 6). ``td_max`` is per-``AgentGridParameters``;
most scenarios use "no clipping" (``float('inf')``) except Cliff's
``sutton()`` variant (``td_max=10``).
"""
from __future__ import annotations

from src.core.gridrl.action_grid import ActionGrid
from src.core.gridrl.agent_grid_parameters import AgentGridParameters
from src.core.gridrl.informer_grid_params import InformerGridParamsI
from src.core.gridrl.state_action_grid import StateActionGrid
from src.core.gridrl.state_grid import StateGrid
from src.core.util.math_util import clip


class StateActionMemoryGrid:
    def __init__(self, agent_parameters: AgentGridParameters,
                 informer_params: InformerGridParamsI,
                 map_value: dict[StateActionGrid, float] | None = None) -> None:
        self.agent_parameters = agent_parameters
        self.informer_params = informer_params
        self._map_value: dict[StateActionGrid, float] = {} if map_value is None else map_value

    @staticmethod
    def of(agent_parameters: AgentGridParameters,
           informer_params: InformerGridParamsI) -> "StateActionMemoryGrid":
        return StateActionMemoryGrid(agent_parameters, informer_params, {})

    def read(self, state_or_sa: StateGrid | StateActionGrid, action: ActionGrid | None = None) -> float:
        """Overload of Java's ``read(state, action)`` / ``read(sa)``: pass
        either a ``StateGrid`` + ``ActionGrid``, or a single ``StateActionGrid``."""
        sa = state_or_sa if action is None else StateActionGrid.of(state_or_sa, action)
        return self._map_value.get(sa, self.agent_parameters.default_value_state_action)

    def get_number_of_fitted_state_actions(self) -> int:
        return len(self._map_value)

    def read_action_values_in_state(self, state: StateGrid) -> dict[ActionGrid, float]:
        return {a: self.read(StateActionGrid.of(state, a))
                for a in self.informer_params.get_valid_actions()}

    def get_value_of_best_action(self, state: StateGrid) -> float:
        return max(self.read_action_values_in_state(state).values())

    def fit(self, state: StateGrid, action: ActionGrid, value_tar: float, learning_rate: float) -> float:
        sa = StateActionGrid.of(state, action)
        td_max = self.agent_parameters.td_max
        if not td_max > 0:
            raise ValueError("TD error clipping threshold must be positive")
        val_old = self.read(sa)
        err = clip(value_tar - val_old, -td_max, td_max)
        self.write(sa, val_old + learning_rate * err)
        return err

    def write(self, sa: StateActionGrid, value: float) -> None:
        self._map_value[sa] = value

    def __repr__(self) -> str:
        lines = [f"{sa}: {value}" for sa, value in self._map_value.items()]
        return "MemoryGrid{" + "\n".join(lines) + "}"
