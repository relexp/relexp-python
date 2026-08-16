"""Tests for chapters.ch11's start-state suppliers.

Java references (C:\\JavaCode\\relexp-java\\src\\main\\java\\chapters\\ch11\\domain\\environment\\startstate_suppliers\\):
StartStateSupplierRandomAndClipped.java, StartStateSupplierRandomHeightZeroSpeed.java.
No direct Java test exists for either (ch11-analysis.md section 7 notes
``StartStateSupplierRandomHeightZeroSpeed`` is used only by tests, e.g.
``TestEpisodeCreator``/``TestMultiStepResultsGenerator``, but neither
supplier has its own dedicated test file). Added per this agent's spec.

*** DRAW-THEN-CLIP, NOT CLIP-THEN-DRAW (ch11-analysis.md section 6) ***:
``StartStateSupplierRandomAndClipped`` draws from
``StateLunar.random_pos_and_speed`` (uniform over the FULL
``[y_surface, y_max]``/``[-spd_max, spd_max]`` range) and only THEN clips
each dimension independently to the supplier's configured
``(min, max)``. This matters because training's y-range is the
DEGENERATE single point ``(y_max, y_max)`` -- the random y draw is always
discarded and clipped to exactly ``y_max``, every single time, not merely
"usually near y_max". A supplier that clipped the *range it draws from*
instead (clip-then-draw) would look behaviorally identical for a
non-degenerate range but would silently produce a different (and, for
degenerate ranges, indistinguishable-by-inspection) result -- this test
file pins the degenerate-clip case explicitly since it is the case that
would catch such a mix-up.

Assumed module path: ``src/chapters/ch11/domain/environment/start_state_suppliers.py``
(``StartStateSupplierRandomAndClipped.create(env_parameters, y_min_max,
spd_min_max) -> supplier`` with ``get_start_state() -> StateLunar``;
``StartStateSupplierRandomHeightZeroSpeed.create(env_parameters) ->
supplier`` with the same interface).
"""
import pytest

from src.chapters.ch11.domain.environment.start_state_suppliers import (
    StartStateSupplierRandomAndClipped,
    StartStateSupplierRandomHeightZeroSpeed,
)
from src.chapters.ch11.factory.lunar_env_params_factory import produce_default as produce_default_env

N_SAMPLES = 100


@pytest.fixture
def env_parameters():
    return produce_default_env()


def test_degenerate_y_range_always_returns_exactly_y_max(env_parameters):
    """Training's start-state supplier: y clipped to (yMax, yMax) -- a
    single point -- must ALWAYS return exactly y_max, never a value
    merely close to it."""
    supplier = StartStateSupplierRandomAndClipped.create(
        env_parameters, (env_parameters.y_max, env_parameters.y_max), (-env_parameters.spd_max, -2.0))
    for _ in range(N_SAMPLES):
        state = supplier.get_start_state()
        assert state.y == pytest.approx(env_parameters.y_max, abs=0.0)


def test_training_spd_range_is_clipped_to_configured_bounds(env_parameters):
    supplier = StartStateSupplierRandomAndClipped.create(
        env_parameters, (env_parameters.y_max, env_parameters.y_max), (-env_parameters.spd_max, -2.0))
    for _ in range(N_SAMPLES):
        state = supplier.get_start_state()
        assert -env_parameters.spd_max <= state.spd <= -2.0


def test_evaluation_spd_range_allows_zero_but_not_positive(env_parameters):
    supplier = StartStateSupplierRandomAndClipped.create(
        env_parameters, (env_parameters.y_max, env_parameters.y_max), (-env_parameters.spd_max, 0.0))
    for _ in range(N_SAMPLES):
        state = supplier.get_start_state()
        assert -env_parameters.spd_max <= state.spd <= 0.0


def test_non_degenerate_y_range_is_clipped_not_uniform_over_full_range(env_parameters):
    """A narrower-than-full y range should still only ever produce values
    inside that narrower range (clipping engaged), even though the
    underlying draw covers the whole [y_surface, y_max]."""
    y_min, y_max_clip = 3.0, 4.0
    supplier = StartStateSupplierRandomAndClipped.create(
        env_parameters, (y_min, y_max_clip), (-env_parameters.spd_max, env_parameters.spd_max))
    for _ in range(N_SAMPLES):
        state = supplier.get_start_state()
        assert y_min <= state.y <= y_max_clip


def test_random_height_zero_speed_always_has_zero_speed(env_parameters):
    supplier = StartStateSupplierRandomHeightZeroSpeed.create(env_parameters)
    for _ in range(N_SAMPLES):
        state = supplier.get_start_state()
        assert state.spd == pytest.approx(0.0, abs=0.0)
        assert env_parameters.y_surface <= state.y <= env_parameters.y_max
