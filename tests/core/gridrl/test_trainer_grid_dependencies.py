"""Tests for the new ``core.gridrl.TrainerGridDependencies``.

Java reference: core.gridrl.TrainerGridDependencies
(C:\\JavaCode\\relexp-java\\src\\main\\java\\core\\gridrl\\TrainerGridDependencies.java)

This is the stateful bundle both chapter-4 trainers
(``TrainerOneStepTdQLearning``/``TrainerOneStepTdSarsa``) drive their
episode loops through directly (ch4-analysis.md section 4/10: "a large,
stateful god object... the chapter-converter should resist the urge to
'clean up' its API surface"). No direct Java test exists; this file pins
the convenience methods both trainers call, using minimal fakes for
``agent``/``environment``/``start_state_supplier``/``informer_params`` so
the wiring can be tested before chapter 4's own domain classes exist.

RL-correctness risks this suite specifically targets (this agent's spec,
"RL correctness" section):
* learning rate and prob-random must be indexed by EPISODE index, only
  (ch4-analysis.md section 6: "within a single episode, the learning rate
  and epsilon are constant across all steps; they only decay
  episode-over-episode").
* ``update_agent_memory_from_experience`` must use the LEARNING RATE
  schedule, never the prob-random schedule, when calling
  ``agent.fit_memory`` -- a plausible copy-paste swap bug this test uses
  deliberately distinguishable constant schedules to catch.
* ``not_terminal_state_and_not_too_many_steps`` must combine BOTH the
  terminal check and the step-count cap (Java:
  ``!isTerminal(s) && counters.stepCounter().isNotExceeded()``).
* ``reset_before_episode`` must clear the per-episode experience buffer
  used by ``get_progress_measures`` (Java: ``counters.stepCounter().reset();
  experiences.clear();``) -- catches "failure to reset episodes".
* ``is_correct_environment_names_for_parameters`` must check every one of
  agent/trainer-parameters/start-state-supplier against the ENVIRONMENT's
  name (Java: three separate equality checks, all against
  ``environment.name()``).
"""
import math

import pytest

from src.core.gridrl.action_grid import ActionGrid
from src.core.gridrl.agent_grid_parameters import AgentGridParameters
from src.core.gridrl.experience_grid import ExperienceGrid
from src.core.gridrl.state_grid import StateGrid
from src.core.gridrl.step_return_grid import StepReturnGrid
from src.core.gridrl.trainer_grid_dependencies import TrainerGridDependencies
from src.core.gridrl.trainer_grid_parameters import TrainerGridParameters

ENV_NAME = "Fake"


class _FakeAgent:
    def __init__(self, environment_name=ENV_NAME):
        self.agent_parameters = AgentGridParameters(
            environment_name, 0.0, 1.0, math.inf)
        self.choose_action_calls = []
        self.fit_memory_calls = []

    def choose_action(self, state, prob_random):
        self.choose_action_calls.append((state, prob_random))
        return ActionGrid.E

    def fit_memory(self, experience, learning_rate):
        self.fit_memory_calls.append((experience, learning_rate))

    def calculate_value_target(self, experience):
        return 1.0

    def read(self, state, action):
        return 0.5

    def read_value(self, state):
        return 0.5


class _FakeEnvironment:
    def __init__(self, name=ENV_NAME):
        self._name = name
        self.step_calls = []

    def name(self):
        return self._name

    def step(self, state, action):
        self.step_calls.append((state, action))
        return StepReturnGrid.of_not_terminal(StateGrid.of(state.x + 1, state.y), reward=-1.0)


class _FakeStartStateSupplier:
    def __init__(self, name=ENV_NAME, start=None):
        self._name = name
        self._start = start or StateGrid.of(0, 0)

    def environment_name(self):
        return self._name

    def get_start_state(self):
        return self._start


class _FakeInformerParams:
    def __init__(self, terminal_states=()):
        self._terminal = set(terminal_states)

    def is_terminal(self, state):
        return state in self._terminal


def _trainer_params(n_steps_max=5, n_episodes=4, lr=(0.5, 0.5), prob=(0.3, 0.3),
                     env_name=ENV_NAME):
    return TrainerGridParameters(
        environment_name=env_name, n_steps_max=n_steps_max, n_episodes=n_episodes,
        n_steps_horizon=1, learning_rate_start_and_end=lr,
        prob_random_action_start_and_end=prob, penalty_action_correction=1.0,
    )


def _build(agent=None, environment=None, trainer_params=None, supplier=None, informer=None):
    return TrainerGridDependencies.of(
        agent or _FakeAgent(),
        environment or _FakeEnvironment(),
        trainer_params or _trainer_params(),
        supplier or _FakeStartStateSupplier(),
        informer or _FakeInformerParams(),
    )


def test_get_start_state_delegates_to_the_supplier():
    start = StateGrid.of(3, 3)
    d = _build(supplier=_FakeStartStateSupplier(start=start))
    assert d.get_start_state() == start


def test_is_terminal_delegates_to_informer_params():
    terminal_state = StateGrid.of(9, 9)
    d = _build(informer=_FakeInformerParams(terminal_states=[terminal_state]))
    assert d.is_terminal(terminal_state) is True
    assert d.is_terminal(StateGrid.of(0, 0)) is False


def test_get_nof_episodes_matches_trainer_parameters():
    d = _build(trainer_params=_trainer_params(n_episodes=42))
    assert d.get_nof_episodes() == 42


def test_max_nof_steps_matches_trainer_parameters():
    d = _build(trainer_params=_trainer_params(n_steps_max=17))
    assert d.max_nof_steps() == 17


def test_is_correct_environment_names_true_when_everything_matches():
    d = _build()
    assert d.is_correct_environment_names_for_parameters() is True


def test_is_correct_environment_names_false_when_agent_environment_name_mismatched():
    d = _build(agent=_FakeAgent(environment_name="Other"))
    assert d.is_correct_environment_names_for_parameters() is False


def test_is_correct_environment_names_false_when_trainer_parameters_mismatched():
    d = _build(trainer_params=_trainer_params(env_name="Other"))
    assert d.is_correct_environment_names_for_parameters() is False


def test_is_correct_environment_names_false_when_start_state_supplier_mismatched():
    d = _build(supplier=_FakeStartStateSupplier(name="Other"))
    assert d.is_correct_environment_names_for_parameters() is False


def test_choose_action_returns_the_agents_choice():
    d = _build()
    assert d.choose_action(StateGrid.of(0, 0), 0) == ActionGrid.E


def test_choose_action_passes_the_prob_random_decay_output_not_the_learning_rate():
    """Constant, DISTINGUISHABLE schedules (lr=0.5, prob_random=0.3) so a
    swap between the two would be caught even at ei=0."""
    agent = _FakeAgent()
    d = _build(agent=agent, trainer_params=_trainer_params(lr=(0.5, 0.5), prob=(0.3, 0.3)))
    d.choose_action(StateGrid.of(0, 0), 2)
    _, prob_passed = agent.choose_action_calls[-1]
    assert prob_passed == pytest.approx(0.3)


def test_learning_rate_and_prob_random_are_indexed_by_episode_and_decay_independently():
    d = _build(trainer_params=_trainer_params(
        n_episodes=10, lr=(0.9, 0.1), prob=(0.9, 0.01)))
    assert d.learning_rate(0) > d.learning_rate(9)
    assert d.prob_random(0) > d.prob_random(9)
    # decaying to different end points -> must not be accidentally aliased
    assert d.learning_rate(9) != pytest.approx(d.prob_random(9))


def test_update_agent_memory_from_experience_uses_the_learning_rate_not_prob_random():
    """The classic copy-paste swap bug this test targets: if
    `updateAgentMemoryFromExperience` accidentally passed
    `probRandomDecay().calcOut(ei)` instead of `lrDecay().calcOut(ei)`,
    this would catch it via the distinguishable constant schedules."""
    agent = _FakeAgent()
    d = _build(agent=agent, trainer_params=_trainer_params(lr=(0.5, 0.5), prob=(0.9, 0.9)))
    sr = StepReturnGrid.of_not_terminal(StateGrid.of(1, 0), reward=-1.0)
    e = ExperienceGrid.of_sars(StateGrid.of(0, 0), ActionGrid.E, sr)
    d.update_agent_memory_from_experience(e, 0)
    _, lr_used = agent.fit_memory_calls[-1]
    assert lr_used == pytest.approx(0.5)
    assert lr_used != pytest.approx(0.9)


def test_not_terminal_state_and_not_too_many_steps_true_at_episode_start():
    d = _build(trainer_params=_trainer_params(n_steps_max=3))
    assert d.not_terminal_state_and_not_too_many_steps(StateGrid.of(0, 0)) is True


def test_not_terminal_state_and_not_too_many_steps_false_for_a_terminal_state():
    terminal = StateGrid.of(5, 5)
    d = _build(informer=_FakeInformerParams(terminal_states=[terminal]),
               trainer_params=_trainer_params(n_steps_max=3))
    assert d.not_terminal_state_and_not_too_many_steps(terminal) is False


def test_not_terminal_state_and_not_too_many_steps_false_once_step_cap_reached():
    d = _build(trainer_params=_trainer_params(n_steps_max=2))
    d.increase_step_counter()
    d.increase_step_counter()
    assert d.not_terminal_state_and_not_too_many_steps(StateGrid.of(0, 0)) is False


def test_take_action_delegates_to_environment_step():
    environment = _FakeEnvironment()
    d = _build(environment=environment)
    sr = d.take_action(StateGrid.of(0, 0), ActionGrid.E)
    assert sr.s_next == StateGrid.of(1, 0)
    assert environment.step_calls == [(StateGrid.of(0, 0), ActionGrid.E)]


def test_reset_before_episode_clears_the_step_counter():
    d = _build(trainer_params=_trainer_params(n_steps_max=2))
    d.increase_step_counter()
    d.increase_step_counter()
    assert d.not_terminal_state_and_not_too_many_steps(StateGrid.of(0, 0)) is False
    d.reset_before_episode()
    assert d.not_terminal_state_and_not_too_many_steps(StateGrid.of(0, 0)) is True


def test_reset_before_episode_clears_the_experience_buffer():
    d = _build()
    sr = StepReturnGrid.of_not_terminal(StateGrid.of(1, 0), reward=-1.0)
    e = ExperienceGrid.of_sars(StateGrid.of(0, 0), ActionGrid.E, sr)
    d.save_experience_for_recording(e)
    assert len(d.experiences) == 1
    d.reset_before_episode()
    assert len(d.experiences) == 0


def test_save_experience_for_recording_appends_to_the_buffer():
    d = _build()
    sr = StepReturnGrid.of_not_terminal(StateGrid.of(1, 0), reward=-1.0)
    e1 = ExperienceGrid.of_sars(StateGrid.of(0, 0), ActionGrid.E, sr)
    e2 = ExperienceGrid.of_sars(StateGrid.of(1, 0), ActionGrid.E, sr)
    d.save_experience_for_recording(e1)
    d.save_experience_for_recording(e2)
    assert d.experiences == [e1, e2]


def test_get_progress_measures_summarizes_the_recorded_episode():
    """agent.calculate_value_target -> 1.0, agent.read -> 0.5 (fixed by
    the fake), so td == |1.0 - 0.5| == 0.5 for every recorded experience;
    sum_rewards/n_steps come from the two -1.0-reward experiences."""
    d = _build()
    sr = StepReturnGrid.of_not_terminal(StateGrid.of(1, 0), reward=-1.0)
    e1 = ExperienceGrid.of_sars(StateGrid.of(0, 0), ActionGrid.E, sr)
    e2 = ExperienceGrid.of_sars(StateGrid.of(1, 0), ActionGrid.E, sr)
    d.save_experience_for_recording(e1)
    d.save_experience_for_recording(e2)
    pm = d.get_progress_measures()
    assert pm.sum_rewards == pytest.approx(-2.0)
    assert pm.n_steps == 2
    assert pm.td_error == pytest.approx(0.5)
