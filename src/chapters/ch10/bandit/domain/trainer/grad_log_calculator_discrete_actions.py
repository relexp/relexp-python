"""Softmax policy-gradient log-derivative for a discrete action:
``grad_log(z_i) = onehot(index_action)[i] - prob_array[i]``.
"""
from __future__ import annotations


def calc(index_action: int, prob_array: list[float]) -> list[float]:
    return [(1.0 if i == index_action else 0.0) - p for i, p in enumerate(prob_array)]
