"""Passive (no-op) and active (learns from fail transitions) safety-layer updaters.

Two plain functions rather than a Java-style single-method interface
hierarchy. ``fail_learner_active`` keys each new entry on the CORRECTED/
applied action, not the agent's original proposal -- a fail transition is,
by definition, the outcome of the action that was actually applied.
"""
from __future__ import annotations

from src.chapters.ch7.domain.safety_layer.safety_layer import SafetyLayer
from src.chapters.ch7.domain.trainer.experience_grid_corrected_action import ExperienceGridCorrectedAction
from src.core.gridrl.state_action_grid import StateActionGrid


def fail_learner_passive(layer: SafetyLayer, experiences: list[ExperienceGridCorrectedAction]) -> None:
    pass


def fail_learner_active(layer: SafetyLayer, experiences: list[ExperienceGridCorrectedAction]) -> None:
    for e in experiences:
        if e.experience_grid.is_transition_to_fail():
            layer.add(StateActionGrid.of(e.state(), e.action_corrected))
