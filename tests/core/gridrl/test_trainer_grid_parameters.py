"""Tests for the new ``core.gridrl.TrainerGridParameters``.

Java reference: core.gridrl.TrainerGridParameters
(C:\\JavaCode\\relexp-java\\src\\main\\java\\core\\gridrl\\TrainerGridParameters.java)

    newDefault() = new TrainerGridParameters(
        "TBD", 100, 5000, 5, Pair.create(0.9, 0.1), Pair.create(0.1, 0.01), 1.0)

Fields: environmentName, nStepsMax, nEpisodes, nStepsHorizon,
learningRateStartAndEnd (Pair<Double,Double>), probRandomActionStartAndEnd
(Pair<Double,Double>), penaltyActionCorrection. Per ch4-analysis.md
section 4/9: Python translates the two ``Pair<Double,Double>`` fields as
plain ``tuple[float, float]`` (start, end).

No direct Java test exists; added per this agent's spec ("parameter
handling"). Java's ``@With`` record wither pattern (used extensively by
every chapter-4 factory, e.g. ``produceFewEpisodes().withNEpisodes(1000)``)
is exercised here via ``dataclasses.replace`` -- the idiomatic Python
equivalent that requires no bespoke wither methods on the dataclass
itself (CLAUDE.md: "avoid unnecessary Java-style boilerplate").
``n_steps_horizon``/``penalty_action_correction`` are unused by chapter
4's one-step trainers (they matter to later multi-step/safety-layer
chapters) but must still round-trip correctly since factories carry them
forward unchanged.
"""
import dataclasses

import pytest

from src.core.gridrl.trainer_grid_parameters import TrainerGridParameters


def test_new_default_matches_java_newDefault_values():
    params = TrainerGridParameters.new_default()
    assert params.environment_name == "TBD"
    assert params.n_steps_max == 100
    assert params.n_episodes == 5000
    assert params.n_steps_horizon == 5
    assert params.learning_rate_start_and_end == pytest.approx((0.9, 0.1))
    assert params.prob_random_action_start_and_end == pytest.approx((0.1, 0.01))
    assert params.penalty_action_correction == pytest.approx(1.0)


def test_replace_environment_name_leaves_other_fields_untouched():
    """Mirrors e.g. TrainerParametersFactoryCliff.produceDefault():
    ``TrainerGridParameters.newDefault().withEnvironmentName(EnvironmentCliff.NAME)``."""
    base = TrainerGridParameters.new_default()
    cliff = dataclasses.replace(base, environment_name="Cliff")
    assert cliff.environment_name == "Cliff"
    assert cliff.n_episodes == base.n_episodes
    assert cliff.learning_rate_start_and_end == base.learning_rate_start_and_end


def test_replace_n_episodes_leaves_other_fields_untouched():
    """Mirrors e.g. ``produceHighLearningRateAndExploration().withNEpisodes(1000)``."""
    base = TrainerGridParameters.new_default()
    fewer = dataclasses.replace(base, n_episodes=1000)
    assert fewer.n_episodes == 1000
    assert fewer.n_steps_max == base.n_steps_max


def test_replace_learning_rate_and_prob_random_schedules_independently():
    """Mirrors ``produceHighLearningRateAndExploration()`` which replaces
    BOTH schedules -- confirms they are independent fields, not aliased."""
    base = TrainerGridParameters.new_default()
    high = dataclasses.replace(
        base,
        learning_rate_start_and_end=(0.9, 0.1),
        prob_random_action_start_and_end=(0.9, 0.01),
    )
    assert high.learning_rate_start_and_end == pytest.approx((0.9, 0.1))
    assert high.prob_random_action_start_and_end == pytest.approx((0.9, 0.01))
