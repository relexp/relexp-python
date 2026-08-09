"""Line chart visualizing the shape of the logarithmic decay schedule.

Java reference: run.ch3.RunnerLogarithmicDecay's inline
``ManyLinesChartCreator`` usage
(C:\\JavaCode\\relexp-java\\src\\run\\java\\ch3\\RunnerLogarithmicDecay.java)
-- no dedicated Java plotting class exists for this chart (it's built
inline in the runner via shared, not-yet-translated XChart
infrastructure); consolidated here into a small, testable chapter-3
plotting function per CLAUDE.md's "prefer plotting functions that return
figure or axes objects" guidance.

One line per starting value in ``starts``; x = iterations
``0..iteration_end-1`` (Java: ``ListCreatorUtil.createFromStartWithStepWithNofItems(0, 1,
ITERATION_END)``, i.e. ``ITERATION_END`` points starting at 0); y =
``LogarithmicDecay.of(start, out_end, iteration_end).calc_out(t)`` -- Java
reuses ``ITERATION_END`` as BOTH the point count AND the decay's
``timeEnd``, preserved here rather than "fixed". Legend label per line is
``str(float(start))`` (e.g. "90.0", not "90") to match Java's
``String.valueOf(double)`` on unboxed doubles exactly -- see
ch3-test-notes.md's documented Java-source-vs-analysis-doc discrepancy.
"""
from __future__ import annotations

import matplotlib.axes
import matplotlib.pyplot as plt

from src.core.gadget.math.logarithmic_decay import LogarithmicDecay


def plot_logarithmic_decay(
    starts: list[float],
    out_end: float,
    iteration_end: int,
    ax: matplotlib.axes.Axes | None = None,
) -> matplotlib.axes.Axes:
    if ax is None:
        _, ax = plt.subplots()

    x_list = list(range(iteration_end))
    for start in starts:
        decay = LogarithmicDecay.of(start, out_end, iteration_end)
        y_list = [decay.calc_out(t) for t in x_list]
        ax.plot(x_list, y_list, label=str(float(start)))

    ax.set_xlabel("Iteration")
    ax.set_ylabel("Learning rate (%)")
    ax.legend()
    return ax
