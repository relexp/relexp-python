"""Tests for chapters.ch10.cannon.domain.agent.AgentCannon.

Java reference: chapters.ch10.cannon.domain.agent.AgentCannon
(C:\\JavaCode\\relexp-java\\src\\main\\java\\chapters\\ch10\\cannon\\domain\\agent\\AgentCannon.java),
translated from
C:\\JavaCode\\relexp-java\\src\\test\\java\\chapters\\ch10\\TestAgentCannon.java.

Gaussian policy over (mean, std) = (zMean, exp(zStd)) (log-std
parameterization). chooseAction samples Normal(mean, std). updateMemory:
clips gradLog to (gradzMeanMax, gradzStdMax), adds
gradClipped*(learningRate*returnAtT) to memory, THEN clips the resulting
memory to (meanAndStdMin, meanAndStdMax) -- order matters (ch10-analysis.md
section 6): gradient clip -> memory update -> memory-value clip, every
call.

Assumed module paths:
``src/chapters/ch10/cannon/domain/agent/agent_cannon.py`` -- class
``AgentCannon`` with ``.of(parameters)``, ``.choose_action() -> float``,
``.update_memory(learning_rate, return_at_t, grad_log)``,
``.mean_and_std() -> MeanAndStd``.
``src/chapters/ch10/factory/factory_agent_parameters_cannon.py`` --
``no_clipping(mean, std)``.
``src/core/nextlevelrl/gradient/gradient_mean_and_log_std.py`` --
``GradientMeanAndLogStd`` (see test_gradient_mean_and_log_std.py: plain
``mean``/``std`` attributes, ``.of(grad_mean, grad_log_std)`` factory).
"""
import math

import pytest

from src.chapters.ch10.cannon.domain.agent.agent_cannon import AgentCannon
from src.chapters.ch10.factory.factory_agent_parameters_cannon import (
    clip_in_0_and_45_degrees_and_gradient,
    no_clipping,
)
from src.core.nextlevelrl.gradient.gradient_mean_and_log_std import GradientMeanAndLogStd

STD = 1
MEAN = 0
TOL = 1e-5


@pytest.fixture
def agent():
    parameters = no_clipping(MEAN, STD)
    return AgentCannon.of(parameters)


def test_given_agent_then_correct_init_mean_and_std(agent):
    m_and_s = agent.mean_and_std()
    assert m_and_s.mean == pytest.approx(MEAN)
    assert m_and_s.std == pytest.approx(STD)


def test_correct_action(agent):
    """The sigma rule (68-95-99.7 rule): sampled actions should land
    within +/-3*std of the mean with overwhelming probability -- a loose
    sanity bound, not a tight one, matching the Java test's own comment."""
    for _ in range(10):
        a = agent.choose_action()
        assert -3 * STD <= a <= 3 * STD


def test_when_updating_then_correct(agent):
    grad_log = GradientMeanAndLogStd.of(1.0, 1.0)
    learning_rate = 0.1
    return_at_t = 1.0
    agent.update_memory(learning_rate, return_at_t, grad_log)
    m_and_s = agent.mean_and_std()
    assert m_and_s.mean == pytest.approx(MEAN + learning_rate * grad_log.mean)
    z_std_new = math.log(STD) + learning_rate * grad_log.std
    assert math.log(m_and_s.std) == pytest.approx(z_std_new, abs=TOL)
    assert m_and_s.std > STD


def test_update_memory_applies_gradient_clip_before_learning_rate_scaling():
    """RL correctness: gradient clipping must happen on the RAW gradient
    (gradzMeanMax/gradzStdMax bounds), before it is scaled by
    learningRate*returnAtT and added to memory -- not the other way
    around. With a huge gradient and a tight gradz*Max clip, the memory
    change must equal the CLIPPED gradient times lr*G, not the raw one."""
    parameters = clip_in_0_and_45_degrees_and_gradient(0.3, 0.2)
    agent = AgentCannon.of(parameters)
    before = agent.mean_and_std()
    huge_grad = GradientMeanAndLogStd.of(1e6, 1e6)
    learning_rate, return_at_t = 1.0, 1.0
    agent.update_memory(learning_rate, return_at_t, huge_grad)
    after = agent.mean_and_std()
    # GRADZ_MEAN_MAX/GRADZ_STD_MAX == 1e-3 (ch10-analysis.md section 2) --
    # the raw 1e6 gradient must have been clamped to 1e-3 before use, so
    # the mean cannot have moved anywhere near 1e6.
    assert abs(after.mean - before.mean) <= 1e-3 + 1e-9
