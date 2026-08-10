"""Parameters for an agent in a grid environment.

Java reference: core.gridrl.AgentGridParameters
(C:\\JavaCode\\relexp-java\\src\\main\\java\\core\\gridrl\\AgentGridParameters.java)

Java is a ``@Builder @With record(environmentName, defaultValueStateAction,
discountFactor, tdMax)``. Translated as a frozen dataclass with the same
four fields (ch4-analysis.md section 4/9). ``td_max`` is the TD-error
clipping threshold applied by ``StateActionMemoryGrid.fit``; Java's
"no clipping if large" sentinel (``Double.MAX_VALUE``) is translated as
Python's ``float("inf")`` -- functionally equivalent, since ``abs(x) <
inf`` is always true.
"""
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class AgentGridParameters:
    environment_name: str
    default_value_state_action: float
    discount_factor: float
    td_max: float
