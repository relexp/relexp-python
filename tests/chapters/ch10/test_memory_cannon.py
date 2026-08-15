"""Tests for chapters.ch10.cannon.domain.agent.MemoryCannon.

Java reference: chapters.ch10.cannon.domain.agent.MemoryCannon
(C:\\JavaCode\\relexp-java\\src\\main\\java\\chapters\\ch10\\cannon\\domain\\agent\\MemoryCannon.java),
translated from
C:\\JavaCode\\relexp-java\\src\\test\\java\\chapters\\ch10\\TestMemoryCannon.java.

Stores z-values (zMean, zStd); mean()=zMean, std()=exp(zStd) (log-std
parameterization -- ch10-analysis.md section 6). add(gradLog, alphaG):
zMean += gradLog.mean()*alphaG, zStd += gradLog.std()*alphaG. clip():
clips zMean to [meanAndStdMin.mean, meanAndStdMax.mean] and zStd to
[log(meanAndStdMin.std), log(meanAndStdMax.std)] -- the clip bounds for
zStd are LOGS of the std bounds (precomputed by
AgentParametersCannon.min_z_std()/max_z_std()), not raw std bounds.

Assumed module paths:
``src/chapters/ch10/cannon/domain/agent/memory_cannon.py`` -- class
``MemoryCannon`` with ``.of(parameters)``, ``.mean()``, ``.std()``,
``.add(grad_log, alpha_g)``, ``.clip()``.
``src/chapters/ch10/cannon/domain/agent/agent_parameters_cannon.py`` --
dataclass ``AgentParametersCannon(mean_and_std_init, mean_and_std_min,
mean_and_std_max, gradz_mean_max, gradz_std_max)``.
"""
import math

import pytest

from src.chapters.ch10.cannon.domain.agent.agent_parameters_cannon import AgentParametersCannon
from src.chapters.ch10.cannon.domain.agent.memory_cannon import MemoryCannon
from src.chapters.ch10.factory.factory_agent_parameters_cannon import no_clipping
from src.core.gadget.math.mean_and_std import MeanAndStd
from src.core.nextlevelrl.gradient.gradient_mean_and_log_std import GradientMeanAndLogStd

Z_MEAN = 0.0
MEAN = 0.0
Z_STD = 1.0
STD = math.exp(Z_STD)
TOL = 1e-9


@pytest.fixture
def parameters():
    return AgentParametersCannon(
        mean_and_std_init=MeanAndStd.of(MEAN, STD),
        mean_and_std_min=MeanAndStd.of(-1.0, 0.0),
        mean_and_std_max=MeanAndStd.of(1.0, 2.0),
        gradz_mean_max=1e-3,
        gradz_std_max=1e-3,
    )


@pytest.fixture
def memory_cannon(parameters):
    return MemoryCannon.of(parameters)


def test_mean_and_std_initialization(memory_cannon):
    assert memory_cannon.mean() == pytest.approx(MEAN, abs=TOL)
    assert memory_cannon.std() == pytest.approx(STD, abs=TOL)


def test_add(memory_cannon):
    grad_log = GradientMeanAndLogStd.of(1.0, 0.5)
    alpha_g = 0.1
    memory_cannon.add(grad_log, alpha_g)
    assert memory_cannon.mean() == pytest.approx(MEAN + alpha_g * grad_log.mean, abs=TOL)
    assert memory_cannon.std() == pytest.approx(math.exp(Z_STD + alpha_g * grad_log.std), abs=TOL)


def test_clip_clamps_out_of_range_values():
    parameters = AgentParametersCannon(
        mean_and_std_init=MeanAndStd.of(2.0, 3.0),
        mean_and_std_min=MeanAndStd.of(-1.0, 0.0),
        mean_and_std_max=MeanAndStd.of(1.0, 2.0),
        gradz_mean_max=1e-3,
        gradz_std_max=1e-3,
    )
    memory_cannon = MemoryCannon.of(parameters)
    memory_cannon.clip()
    assert memory_cannon.mean() == pytest.approx(1.0, abs=TOL)
    assert memory_cannon.std() == pytest.approx(2.0, abs=TOL)


def test_clip_no_change_when_already_in_range():
    parameters = no_clipping(0.5, 1.5)
    memory_cannon = MemoryCannon.of(parameters)
    memory_cannon.clip()
    assert memory_cannon.mean() == pytest.approx(0.5, abs=TOL)
    assert memory_cannon.std() == pytest.approx(1.5, abs=TOL)


def test_clip_bounds_zstd_in_log_space_not_raw_std_space():
    """RL correctness (ch10-analysis.md section 6/10): the zStd clip
    bound must be log(meanAndStdMin.std)/log(meanAndStdMax.std) --
    clipping done directly in z-space against precomputed log bounds, not
    by clipping the exponentiated std and re-logging it. Use min/max std
    bounds where the log transform makes a detectable difference
    (asymmetric around 1) to catch an accidental clip-after-exp bug."""
    parameters = AgentParametersCannon(
        mean_and_std_init=MeanAndStd.of(0.0, math.exp(10.0)),  # zStd way above the max
        mean_and_std_min=MeanAndStd.of(-1.0, math.exp(-2.0)),
        mean_and_std_max=MeanAndStd.of(1.0, math.exp(3.0)),
        gradz_mean_max=1e-3,
        gradz_std_max=1e-3,
    )
    memory_cannon = MemoryCannon.of(parameters)
    memory_cannon.clip()
    assert memory_cannon.std() == pytest.approx(math.exp(3.0), rel=1e-6)


def test_add_is_cumulative():
    parameters = no_clipping(0.0, 1.0)
    memory_cannon = MemoryCannon.of(parameters)
    grad_log = GradientMeanAndLogStd.of(0.5, 0.0)
    memory_cannon.add(grad_log, 0.1)
    memory_cannon.add(grad_log, 0.1)
    assert memory_cannon.mean() == pytest.approx(0.1, abs=TOL)
