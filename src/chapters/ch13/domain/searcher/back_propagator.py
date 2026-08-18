"""MCTS backpropagation. If the current iteration's path contains ANY
failure -- anywhere in either the tree-node portion or the simulation
portion -- the WHOLE backup uses the "defensive" (lower discount, lower
learning-rate) regime instead of the normal one. Only tree nodes are
updated (simulation experiences never become tree nodes).
"""
from __future__ import annotations

from typing import Generic, TypeVar

from src.chapters.ch13.domain.searcher.path import Path
from src.chapters.ch13.domain.searcher.searcher_parameters import SearcherParameters

S = TypeVar("S")
A = TypeVar("A")


class BackPropagator(Generic[S, A]):
    def __init__(self, searcher_settings: SearcherParameters):
        self.searcher_settings = searcher_settings

    @staticmethod
    def of(searcher_settings: SearcherParameters) -> "BackPropagator[S, A]":
        return BackPropagator(searcher_settings)

    def update(self, path: Path[S, A]) -> bool:
        is_defensive_backup = path.is_any_fail()
        discount = self._get_discount(is_defensive_backup)
        returns = path.returns(discount)
        learning_rate = self._get_learning_rate(is_defensive_backup)
        for i, node in enumerate(path.nodes):
            node.update(learning_rate, returns[i])
        return is_defensive_backup

    def _get_learning_rate(self, is_defensive_backup: bool) -> float:
        return (self.searcher_settings.learning_rate_defensive if is_defensive_backup
                else self.searcher_settings.learning_rate_normal)

    def _get_discount(self, is_defensive_backup: bool) -> float:
        return (self.searcher_settings.discount_defensive if is_defensive_backup
                else self.searcher_settings.discount_normal)
