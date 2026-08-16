"""Tests for chapters.ch11's ``EpisodeCreator`` -- rolls out one episode
by stepping the environment with agent-chosen actions until terminal or
``nStepsMax`` is reached.

Java reference: chapters.ch11.domain.trainer.core.EpisodeCreator
(C:\\JavaCode\\relexp-java\\src\\main\\java\\chapters\\ch11\\domain\\trainer\\core\\EpisodeCreator.java),
translated from
C:\\JavaCode\\relexp-java\\src\\test\\java\\chapters\\ch11\\TestEpisodeCreator.java.

An untrained (zero-weight) agent, dropped from a random height with zero
initial speed, applies (approximately) zero thrust everywhere -- so it
free-falls and always ends the episode in a failed transition (excess
crash speed). This is a regression smoke test for the
environment/agent/episode-rollout wiring as a whole, not just a unit
test of any one piece.

Assumed module paths: ``src/chapters/ch11/domain/trainer/episode_creator.py``
(``EpisodeCreator`` constructed directly from a ``TrainerDependencies``,
``create() -> list[ExperienceLunar]``,
``create_not_exploring() -> list[ExperienceLunar]``),
``src/chapters/ch11/domain/trainer/episode_info.py`` (``EpisodeInfo``
constructed from a list of ``ExperienceLunar``, with
``end_experience()``/``start_experience()``/``n_steps()``/``rewards()``/
``sum_rewards()``),
``src/chapters/ch11/domain/trainer/trainer_dependencies_lunar.py``
(``TrainerDependencies`` dataclass bundling ``agent``, ``environment``,
``trainer_parameters``, ``start_state_supplier``).
"""
import pytest

from src.chapters.ch11.domain.agent.agent_lunar import AgentLunar
from src.chapters.ch11.domain.environment.environment_lunar import EnvironmentLunar
from src.chapters.ch11.domain.environment.start_state_suppliers import (
    StartStateSupplierRandomHeightZeroSpeed,
)
from src.chapters.ch11.domain.trainer.episode_creator import EpisodeCreator
from src.chapters.ch11.domain.trainer.episode_info import EpisodeInfo
from src.chapters.ch11.domain.trainer.trainer_dependencies_lunar import TrainerDependencies
from src.chapters.ch11.factory.lunar_agent_params_factory import new_default as new_default_agent_params
from src.chapters.ch11.factory.lunar_env_params_factory import produce_default as produce_default_env
from src.chapters.ch11.factory.trainer_params_factory import new_default as new_default_trainer_params


@pytest.fixture
def creator():
    ep = produce_default_env()
    ap = new_default_agent_params(ep)
    tp = new_default_trainer_params()
    dependencies = TrainerDependencies(
        agent=AgentLunar.zero_weights(ap, tp, ep),
        environment=EnvironmentLunar.create_default(),
        trainer_parameters=tp,
        start_state_supplier=StartStateSupplierRandomHeightZeroSpeed.create(ep),
    )
    return EpisodeCreator(dependencies)


def test_untrained_agent_episode_always_ends_in_failure(creator):
    experiences = creator.create()
    info = EpisodeInfo(experiences)

    assert info.end_experience().is_transition_to_fail() is True


def test_episode_has_at_least_one_experience(creator):
    experiences = creator.create()
    assert len(experiences) >= 1


def test_episode_never_exceeds_n_steps_max(creator):
    experiences = creator.create()
    n_steps_max = creator.dependencies.trainer_parameters.n_steps_max
    assert len(experiences) <= n_steps_max


def test_first_experience_starts_from_the_start_state_supplier(creator):
    """Each call re-draws a fresh start state (no persisted/incrementing
    seed across calls) -- ch11-analysis.md section 6."""
    experiences1 = creator.create()
    experiences2 = creator.create()
    # Random y draws should (almost certainly) differ across independent episodes.
    assert experiences1[0].state.y != experiences2[0].state.y or experiences1[0].state.spd != experiences2[0].state.spd
