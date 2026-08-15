"""Builds RunnerLinearFitter's fixed 20-point training set: x linearly
spaced over ``[min_x, max_x]``, y a hand-typed noisy roughly-linear
series (not generated from a formula -- literal values reproduced from
the source data set).
"""
from __future__ import annotations

from src.core.gadget.training.train_data import TrainData

_OUT_LIST = [
    4.5 + 1.0, 4.2 + 1.0, 5.2 + 2.0, 5.4 + 2.0, 5.0 + 3.0,
    5.6 + 3.0, 5.0 + 4.0, 5.2 + 4.0, 5.3 + 5.0, 5.6 + 5.0,
    5.0 + 6.0, 5.2 + 6.0, 5.0 + 7.0, 5.1 + 7.0, 4.7 + 8.0,
    4.9 + 8.0, 4.9 + 9.0, 4.7 + 9.0, 5.2 + 10.0, 5.0 + 10.0,
]


def get_train_data(min_x: float, max_x: float) -> TrainData:
    data = TrainData.empty()
    n = len(_OUT_LIST)
    for i, out in enumerate(_OUT_LIST):
        x = min_x + i * (max_x - min_x) / (n - 1)
        data.add_list_in([x], out)
    return data
