"""Small numeric helpers shared across chapters.

Java references:
* core.foundation.util.math.SigmoidFunctionsUtil.sigmoid
  (C:\\JavaCode\\relexp-java\\src\\main\\java\\core\\foundation\\util\\math\\SigmoidFunctionsUtil.java)
* core.foundation.util.math.MathUtil.clip(double, double, double)
  (C:\\JavaCode\\relexp-java\\src\\main\\java\\core\\foundation\\util\\math\\MathUtil.java)

Java splits these across two utility classes (``SigmoidFunctionsUtil``,
``MathUtil``) that each hold many unrelated static helpers. Chapter 2 only
needs ``sigmoid`` and the double-overload of ``clip``, so only those two
are translated here rather than porting either utility class wholesale
(``derSigmoid``, the int-``clip`` overload, and ``MathUtil``'s many other
comparison/formatting helpers are unused by chapter 2 -- add them under
this module, or split further, if a later chapter needs them).
"""
from __future__ import annotations

import math


def sigmoid(x: float) -> float:
    """The logistic function ``1 / (1 + exp(-x))``."""
    return 1.0 / (1.0 + math.exp(-x))


def clip(value: float, min_value: float, max_value: float) -> float:
    """Clamps ``value`` to ``[min_value, max_value]`` inclusive."""
    lower_than_max = min(value, max_value)
    return max(lower_than_max, min_value)
