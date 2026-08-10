"""Tests for the new ``core.learninggadgets.LrAndProbRandDecay``.

Java reference: core.learninggadgets.LrAndProbRandDecay
(C:\\JavaCode\\relexp-java\\src\\main\\java\\core\\learninggadgets\\LrAndProbRandDecay.java)

    of(trainerParameters) = of(
        new LogarithmicDecay(*trainerParameters.learningRateStartAndEnd(), nEpisodes),
        new LogarithmicDecay(*trainerParameters.probRandomActionStartAndEnd(), nEpisodes))

A pair of independent ``LogarithmicDecay`` schedules (already translated
in src/core/gadget/math/logarithmic_decay.py, reused as-is per
ch4-analysis.md section 4), both fit with ``time_end = trainerParameters.nEpisodes()``
-- i.e. BOTH schedules span the full episode count, not e.g. the step
count. No direct Java test exists; added per this agent's spec
("learning-rate behavior... discount-factor behavior").
"""
import pytest

from src.core.gadget.math.logarithmic_decay import LogarithmicDecay
from src.core.gridrl.trainer_grid_parameters import TrainerGridParameters
from src.core.learninggadgets.lr_and_prob_rand_decay import LrAndProbRandDecay


def _trainer_params(n_episodes=100, lr=(0.9, 0.1), prob=(0.9, 0.01)):
    return TrainerGridParameters(
        environment_name="Fake", n_steps_max=10, n_episodes=n_episodes,
        n_steps_horizon=1, learning_rate_start_and_end=lr,
        prob_random_action_start_and_end=prob, penalty_action_correction=1.0,
    )


def test_of_two_decays_stores_them_directly():
    lr_decay = LogarithmicDecay.of(0.9, 0.1, 100)
    prob_decay = LogarithmicDecay.of(0.5, 0.1, 100)
    pair = LrAndProbRandDecay.of(lr_decay, prob_decay)
    assert pair.lr_decay is lr_decay
    assert pair.prob_decay is prob_decay


def test_of_trainer_parameters_builds_matching_decay_schedules():
    params = _trainer_params(n_episodes=50, lr=(0.9, 0.1), prob=(0.9, 0.01))
    pair = LrAndProbRandDecay.of(params)
    expected_lr = LogarithmicDecay.of(0.9, 0.1, 50)
    expected_prob = LogarithmicDecay.of(0.9, 0.01, 50)
    for t in (0, 10, 49):
        assert pair.lr_decay.calc_out(t) == pytest.approx(expected_lr.calc_out(t))
        assert pair.prob_decay.calc_out(t) == pytest.approx(expected_prob.calc_out(t))


def test_of_trainer_parameters_keeps_lr_and_prob_schedules_independent():
    """Distinguishable start/end pairs must not be swapped or aliased."""
    params = _trainer_params(n_episodes=10, lr=(0.5, 0.5), prob=(0.2, 0.2))
    pair = LrAndProbRandDecay.of(params)
    assert pair.lr_decay.calc_out(3) == pytest.approx(0.5)
    assert pair.prob_decay.calc_out(3) == pytest.approx(0.2)


def test_of_trainer_parameters_uses_n_episodes_as_the_schedule_horizon():
    params = _trainer_params(n_episodes=25)
    pair = LrAndProbRandDecay.of(params)
    assert pair.lr_decay.time_end == pytest.approx(25)
    assert pair.prob_decay.time_end == pytest.approx(25)
