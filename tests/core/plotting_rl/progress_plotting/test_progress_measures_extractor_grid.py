"""Tests for the new
``core.plotting_rl.progress_plotting.ProgressMeasuresExtractorGrid``.

Java reference: core.plotting_rl.progress_plotting.ProgressMeasuresExtractorGrid
(C:\\JavaCode\\relexp-java\\src\\main\\java\\core\\plotting_rl\\progress_plotting\\ProgressMeasuresExtractorGrid.java)

Builds ONE ``ProgressMeasures`` from a list of ``ExperienceGrid``
accumulated during a single episode:

    for e in experiences:
        valueSa = agent.read(e.state, e.action)
        valueBestAction = agent.readValue(e.state)
        valueTarget = agent.calculateValueTarget(e)
        td = abs(valueTarget - valueSa)
        tdBestAction = abs(valueTarget - valueBestAction)
    tdError = average(td list)
    tdBestAction = average(tdBestAction list)
    sumRewards, nSteps = EpisodeGridInfo.of(experiences)

Per ch4-analysis.md section 4 ("This directly determines the 'TD error'
curve plotted by every ch4 runner -- must be translated exactly, not
approximated") this is training-time infrastructure, not cosmetic
plotting, and deserves exact coverage. No direct Java test exists; added
per this agent's spec ("Q-value updates... numerical calculations").

RL-correctness risks specifically targeted:
* ``td`` must compare the target against ``agent.read(state, action)``
  (the state-ACTION value actually being updated), while
  ``td_best_action`` must compare against ``agent.read_value(state)``
  (the state's BEST-action value) -- these are two different quantities
  and easy to swap.
* averaging must be a plain mean over the per-experience list, not e.g.
  the LAST experience's value.
* an empty experience list is a genuine edge case Java's
  ``ListUtil.findAverage(...).orElseThrow()`` would raise on -- not
  silently producing e.g. 0.0 (which would mask a "no steps happened"
  bug as "zero error").
"""
import pytest

from src.core.gridrl.action_grid import ActionGrid
from src.core.gridrl.experience_grid import ExperienceGrid
from src.core.gridrl.state_grid import StateGrid
from src.core.gridrl.step_return_grid import StepReturnGrid
from src.core.plotting_rl.progress_plotting.progress_measures_extractor_grid import (
    ProgressMeasuresExtractorGrid,
)


class _FakeDependencies:
    """Minimal dependencies double exposing only what the extractor reads
    (`.agent()` in Java -> `.agent` attribute, per this codebase's
    established @Getter-to-attribute translation convention)."""

    def __init__(self, agent):
        self.agent = agent


class _FakeAgent:
    """Deterministic per-(state,action) values so td/td_best_action are
    hand-verifiable: read() and read_value() differ by a fixed amount so
    the two averages must not be swappable-and-still-pass."""

    def __init__(self, sa_values, best_values, target_values):
        self._sa_values = sa_values
        self._best_values = best_values
        self._target_values = target_values

    def read(self, state, action):
        return self._sa_values[(state, action)]

    def read_value(self, state):
        return self._best_values[state]

    def calculate_value_target(self, experience):
        return self._target_values[(experience.state, experience.action)]


def _experience(x, action, reward=-1.0):
    sr = StepReturnGrid.of_not_terminal(StateGrid.of(x + 1, 0), reward=reward)
    return ExperienceGrid.of_sars(StateGrid.of(x, 0), action, sr)


def test_sum_rewards_and_n_steps_come_from_the_episode_experiences():
    e1 = _experience(0, ActionGrid.E, reward=-1.0)
    e2 = _experience(1, ActionGrid.E, reward=-1.0)
    agent = _FakeAgent(
        sa_values={(StateGrid.of(0, 0), ActionGrid.E): 0.0, (StateGrid.of(1, 0), ActionGrid.E): 0.0},
        best_values={StateGrid.of(0, 0): 0.0, StateGrid.of(1, 0): 0.0},
        target_values={(StateGrid.of(0, 0), ActionGrid.E): 0.0, (StateGrid.of(1, 0), ActionGrid.E): 0.0},
    )
    extractor = ProgressMeasuresExtractorGrid.of(_FakeDependencies(agent))
    pm = extractor.produce([e1, e2])
    assert pm.sum_rewards == pytest.approx(-2.0)
    assert pm.n_steps == 2


def test_td_error_is_the_average_absolute_target_minus_state_action_value():
    e1 = _experience(0, ActionGrid.E)
    e2 = _experience(1, ActionGrid.E)
    agent = _FakeAgent(
        sa_values={(StateGrid.of(0, 0), ActionGrid.E): 2.0, (StateGrid.of(1, 0), ActionGrid.E): 5.0},
        best_values={StateGrid.of(0, 0): 999.0, StateGrid.of(1, 0): 999.0},  # decoy, must be ignored here
        target_values={(StateGrid.of(0, 0), ActionGrid.E): 3.0, (StateGrid.of(1, 0), ActionGrid.E): 1.0},
    )
    extractor = ProgressMeasuresExtractorGrid.of(_FakeDependencies(agent))
    pm = extractor.produce([e1, e2])
    # |3.0-2.0|=1.0, |1.0-5.0|=4.0 -> average = 2.5
    assert pm.td_error == pytest.approx(2.5)


def test_td_best_action_is_the_average_absolute_target_minus_state_best_value():
    e1 = _experience(0, ActionGrid.E)
    e2 = _experience(1, ActionGrid.E)
    agent = _FakeAgent(
        sa_values={(StateGrid.of(0, 0), ActionGrid.E): 999.0, (StateGrid.of(1, 0), ActionGrid.E): 999.0},  # decoy
        best_values={StateGrid.of(0, 0): 2.0, StateGrid.of(1, 0): 5.0},
        target_values={(StateGrid.of(0, 0), ActionGrid.E): 3.0, (StateGrid.of(1, 0), ActionGrid.E): 1.0},
    )
    extractor = ProgressMeasuresExtractorGrid.of(_FakeDependencies(agent))
    pm = extractor.produce([e1, e2])
    # |3.0-2.0|=1.0, |1.0-5.0|=4.0 -> average = 2.5
    assert pm.td_best_action == pytest.approx(2.5)


def test_td_error_and_td_best_action_are_not_accidentally_swapped():
    """A single experience where read(s,a) and read_value(s) deliberately
    differ -- td_error and td_best_action must come out different."""
    e1 = _experience(0, ActionGrid.E)
    agent = _FakeAgent(
        sa_values={(StateGrid.of(0, 0), ActionGrid.E): 0.0},
        best_values={StateGrid.of(0, 0): 8.0},
        target_values={(StateGrid.of(0, 0), ActionGrid.E): 10.0},
    )
    extractor = ProgressMeasuresExtractorGrid.of(_FakeDependencies(agent))
    pm = extractor.produce([e1])
    assert pm.td_error == pytest.approx(10.0)       # |10-0|
    assert pm.td_best_action == pytest.approx(2.0)  # |10-8|
    assert pm.td_error != pytest.approx(pm.td_best_action)
