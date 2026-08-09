from chapters.ch2.domain.fitting.fitting_parameters import FittingParameters


class TabularMemory:
    """Discrete/tabular memory, primarily for value functions."""

    def __init__(self, parameters: FittingParameters):
        self._parameters = parameters
        self._memory: dict[int, float] = {}

    @staticmethod
    def of(parameters: FittingParameters) -> "TabularMemory":
        return TabularMemory(parameters)

    def read(self, index: int) -> float:
        return self._memory.get(index, self._parameters.default_memory_value)

    def write(self, index: int, value: float) -> None:
        self._memory[index] = value

    def size(self) -> int:
        return len(self._memory)
