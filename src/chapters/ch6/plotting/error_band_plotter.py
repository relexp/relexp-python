"""Re-export of ``plot_error_band``, promoted to ``src.core.plotting_rl``
once chapter 7's sweep runner needed the identical mean +/- std vs.
swept-x-axis behavior this module originally introduced for chapter 6.

Kept here so existing chapter-6 imports keep working; new code should
import directly from ``src.core.plotting_rl.error_band_plotter``.
"""
from __future__ import annotations

from src.core.plotting_rl.error_band_plotter import plot_error_band

__all__ = ["plot_error_band"]
