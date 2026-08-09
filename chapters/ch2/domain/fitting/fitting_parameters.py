from dataclasses import dataclass


@dataclass(frozen=True)
class FittingParameters:
    learning_rate: float
    nof_iterations: int
    default_memory_value: float
    range: float
    delta_x: float
    margin: float  # just to make the chart look nice
