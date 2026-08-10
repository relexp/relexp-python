"""A "bag of optional-shaped" per-episode training progress summary.

Java reference: core.plotting_rl.progress_plotting.ProgressMeasures
(C:\\JavaCode\\relexp-java\\src\\main\\java\\core\\plotting_rl\\progress_plotting\\ProgressMeasures.java)

Java is a ``@Builder @With record`` where every field is boxed (``Double``,
``Integer``) and most fields are simply never populated by a given
chapter (chapter 4 only ever sets ``sum_rewards``/``n_steps``/``td_error``/
``td_best_action`` -- ``td_error_clipped``/``grad_mean``/
``grad_mean_clipped``/``std_actor``/``n_memory`` are for other chapters,
e.g. gradient-based agents in ch8-14). Translated as a dataclass with
every field ``Optional[...] = None`` -- do not over-build the unused
fields (ch4-analysis.md section 4/9).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional


@dataclass
class ProgressMeasures:
    sum_rewards: Optional[float] = None
    n_steps: Optional[int] = None
    td_error: Optional[float] = None
    td_best_action: Optional[float] = None
    td_error_clipped: Optional[float] = None
    grad_mean: Optional[float] = None
    grad_mean_clipped: Optional[float] = None
    std_actor: Optional[float] = None
    n_memory: Optional[int] = None
