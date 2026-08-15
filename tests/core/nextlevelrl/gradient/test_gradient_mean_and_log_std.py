"""Tests for the new ``core.nextlevelrl.gradient.GradientMeanAndLogStd``.

Java reference: core.nextlevelrl.gradient.GradientMeanAndLogStd
(C:\\JavaCode\\relexp-java\\src\\main\\java\\core\\nextlevelrl\\gradient\\GradientMeanAndLogStd.java)

No direct Java test exists for this class alone -- it is exercised
indirectly through chapter 10's TestAgentCannon/TestMemoryCannon/
TestGradLogCalculatorContinuousAction. Per ch10-analysis.md sections 4/9,
this is a required new CORE dependency (reused by chapter 11's
AgentLunar per the analysis), a ``(mean, std)`` gradient pair with a
``clip(mean_max, log_std_max)`` method:

    clip(meanMax, logStdMax):
        mean = MathUtil.clip(mean, -meanMax, meanMax)
        std  = MathUtil.clip(std,  -logStdMax, logStdMax)

Note ``std`` on this class holds the gradient w.r.t. *log*-std, not a
gradient w.r.t. std itself -- same field the Java record's ``std()``
accessor reads (the ``logStd`` field), kept for direct comparability
with the Java source (Java's own naming choice, not a Python-side
embellishment).

Idiomatic Python shape, matching this codebase's existing
``core.gadget.math.MeanAndStd`` (frozen dataclass with plain ``mean``/
``std`` attributes and an ``of()`` factory) rather than Java's
method-accessor style -- CLAUDE.md: "avoid unnecessary getters/setters".
The Java source's ``MeanAndLogStd`` inner payload is folded directly
into this class (ch10-analysis.md section 4's suggested collapse; a
plain ``(mean, std)`` dataclass is enough, no separate wrapper needed).

Assumed module path:
``src/core/nextlevelrl/gradient/gradient_mean_and_log_std.py``,
frozen dataclass ``GradientMeanAndLogStd(mean: float, std: float)`` with
a static ``of(grad_mean, grad_log_std)`` factory and a
``clip(mean_max, log_std_max) -> GradientMeanAndLogStd`` method.
"""
import pytest

from src.core.nextlevelrl.gradient.gradient_mean_and_log_std import GradientMeanAndLogStd


def test_of_stores_mean_and_std():
    g = GradientMeanAndLogStd.of(0.27, -0.46)
    assert g.mean == pytest.approx(0.27)
    assert g.std == pytest.approx(-0.46)


def test_clip_leaves_in_range_values_unchanged():
    g = GradientMeanAndLogStd.of(0.5, -0.5)
    clipped = g.clip(1.0, 1.0)
    assert clipped.mean == pytest.approx(0.5)
    assert clipped.std == pytest.approx(-0.5)


def test_clip_clamps_mean_to_symmetric_bound():
    g = GradientMeanAndLogStd.of(5.0, 0.0)
    clipped = g.clip(1e-3, 1e-3)
    assert clipped.mean == pytest.approx(1e-3)


def test_clip_clamps_negative_mean_to_symmetric_lower_bound():
    g = GradientMeanAndLogStd.of(-5.0, 0.0)
    clipped = g.clip(1e-3, 1e-3)
    assert clipped.mean == pytest.approx(-1e-3)


def test_clip_clamps_std_independently_of_mean():
    g = GradientMeanAndLogStd.of(0.0, 10.0)
    clipped = g.clip(1e-3, 2e-3)
    assert clipped.mean == pytest.approx(0.0)
    assert clipped.std == pytest.approx(2e-3)


def test_clip_does_not_mutate_the_original():
    g = GradientMeanAndLogStd.of(5.0, 5.0)
    g.clip(1e-3, 1e-3)
    assert g.mean == pytest.approx(5.0)
    assert g.std == pytest.approx(5.0)
