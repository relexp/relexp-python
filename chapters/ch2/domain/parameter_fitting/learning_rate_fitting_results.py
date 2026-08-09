class LearningRateFittingResults:
    def __init__(self):
        self._map: dict[float, list[float]] = {}

    @staticmethod
    def empty() -> "LearningRateFittingResults":
        return LearningRateFittingResults()

    def add(self, learning_rate: float, outputs: list[float]) -> None:
        self._map[learning_rate] = outputs

    def get_outputs(self, learning_rate: float) -> list[float]:
        return self._map[learning_rate]
