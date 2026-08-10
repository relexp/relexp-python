"""Tests for the new ``chapters.ch4.domain.trainer.TrainerOneStepTdSarsa``.

Java reference: chapters.ch4.domain.trainer.TrainerOneStepTdSarsa
(C:\\JavaCode\\relexp-java\\src\\main\\java\\chapters\\ch4\\domain\\trainer\\TrainerOneStepTdSarsa.java)

Per-episode loop (ch4-analysis.md section 6) -- the DEFINING difference
from Q-Learning's loop (test_trainer_one_step_td_q_learning.py):

    s = start_state
    a = d.choose_action(s, ei)                 # chosen ONCE, BEFORE the loop
    d.reset_before_episode()
    while not_terminal_and_not_too_many_steps(s):
        sr = d.take_action(s, a)
        a_next = d.choose_action(sr.s_next, ei)     # chosen BEFORE building the experience
        e = ExperienceGrid.of_sarsa(s, a, sr, a_next)
        d.update_agent_memory_from_experience(e, ei)
        s = sr.s_next
        a = a_next                                   # carried forward as the NEXT current action
        d.increase_step_counter()
        d.save_experience_for_recording(e)
    recorder.add(d.get_progress_measures())

No direct Java test exists for the trainer's loop mechanics in isolation
(TestTrainersRoad exercises it only indirectly via a full training run --
see test_trainers_road.py, and NOTE its documented naming bug: the
"Sarsa" Java test actually trains AgentQLearningGrid, not AgentSarsaGrid).
Uses the same deterministic 1-D corridor fake environment as
test_trainer_one_step_td_q_learning.py so the two trainers' call
sequences can be compared directly.
"""
import math

import pytest

from src.chapters.ch4.domain.trainer.trainer_one_step_td_sarsa import TrainerOneStepTdSarsa
from src.core.gridrl.action_grid import ActionGrid
from src.core.gridrl.agent_grid_parameters import AgentGridParameters
from src.core.gridrl.state_grid import StateGrid
from src.core.gridrl.step_return_grid import StepReturnGrid
from src.core.gridrl.trainer_grid_dependencies import TrainerGridDependencies
from src.core.gridrl.trainer_grid_parameters import TrainerGridParameters

ENV_NAME = "Corridor"


class _SequenceAgent:
    def __init__(self, environment_name=ENV_NAME, actions=None):
        self.agent_parameters = AgentGridParameters(environment_name, 0.0, 1.0, math.inf)
        self._actions = actions or [ActionGrid.E, ActionGrid.N, ActionGrid.S, ActionGrid.W]
        self._i = 0
        self.calls = []  # ('choose', state, prob_random) | ('fit', experience, learning_rate)

    def choose_action(self, state, prob_random):
        action = self._actions[self._i % len(self._actions)]
        self._i += 1
        self.calls.append(('choose', state, prob_random))
        return action

    def choose_action_no_exploration(self, state):
        return self.choose_action(state, 0.0)

    def fit_memory(self, experience, learning_rate):
        self.calls.append(('fit', experience, learning_rate))

    def calculate_value_target(self, experience):
        return 0.0

    def read(self, state, action):
        return 0.0

    def read_value(self, state):
        return 0.0

    def get_number_of_items_in_memory(self):
        return 0


class _CorridorEnvironment:
    def __init__(self, name=ENV_NAME, terminal_x=3):
        self._name = name
        self._terminal_x = terminal_x
        self.step_calls = []

    def name(self):
        return self._name

    def step(self, state, action):
        self.step_calls.append((state, action))
        x_next = state.x + 1
        return StepReturnGrid.of(
            StateGrid.of(x_next, 0), is_fail=False,
            is_terminal=x_next >= self._terminal_x, reward=-1.0)


class _FixedStartStateSupplier:
    def __init__(self, name=ENV_NAME):
        self._name = name

    def environment_name(self):
        return self._name

    def get_start_state(self):
        return StateGrid.of(0, 0)


class _CorridorInformerParams:
    def __init__(self, terminal_x=3):
        self._terminal_x = terminal_x

    def is_terminal(self, state):
        return state.x >= self._terminal_x


def _trainer_params(n_episodes=1, n_steps_max=10, lr=(0.5, 0.5), prob=(0.3, 0.3),
                     env_name=ENV_NAME):
    return TrainerGridParameters(
        environment_name=env_name, n_steps_max=n_steps_max, n_episodes=n_episodes,
        n_steps_horizon=1, learning_rate_start_and_end=lr,
        prob_random_action_start_and_end=prob, penalty_action_correction=1.0,
    )


def _build_trainer(n_episodes=1, terminal_x=3, agent=None, trainer_params=None):
    agent = agent or _SequenceAgent()
    environment = _CorridorEnvironment(terminal_x=terminal_x)
    dependencies = TrainerGridDependencies.of(
        agent, environment, trainer_params or _trainer_params(n_episodes=n_episodes),
        _FixedStartStateSupplier(), _CorridorInformerParams(terminal_x=terminal_x))
    return TrainerOneStepTdSarsa.of(dependencies), agent, dependencies


def test_of_does_not_validate_environment_names_unlike_q_learnings_of():
    """Documented Java asymmetry (ch4-analysis.md section 6):
    TrainerOneStepTdSarsa.of has NO precondition check, unlike
    TrainerOneStepTdQLearning.of (see the corresponding QL test) --
    preserved exactly, not "fixed" to add a matching check."""
    agent = _SequenceAgent(environment_name="Other")
    environment = _CorridorEnvironment()
    dependencies = TrainerGridDependencies.of(
        agent, environment, _trainer_params(), _FixedStartStateSupplier(),
        _CorridorInformerParams())
    TrainerOneStepTdSarsa.of(dependencies)  # must NOT raise


def test_the_first_action_is_chosen_once_before_the_loop_starts():
    """Call sequence must be choose, choose, fit, choose, fit, choose, fit
    -- an EXTRA leading choose (the pre-loop action pick) that
    Q-Learning's trainer does not have."""
    trainer, agent, _ = _build_trainer(n_episodes=1, terminal_x=3)
    trainer.train()
    kinds = [call[0] for call in agent.calls]
    assert kinds == ["choose", "choose", "fit", "choose", "fit", "choose", "fit"]


def test_experiences_are_built_via_of_sarsa_with_an_action_next_present():
    trainer, agent, _ = _build_trainer(n_episodes=1, terminal_x=3)
    trainer.train()
    fit_experiences = [call[1] for call in agent.calls if call[0] == "fit"]
    assert all(e.action_next is not None for e in fit_experiences)


def test_each_experiences_action_next_is_carried_forward_as_the_next_experiences_action():
    """The on-policy carry-forward: e[i].action_next must equal
    e[i+1].action (the SAME action, chosen once and reused, not
    re-chosen). SequenceAgent's choose() cycle is E, N, S, W -- 4 calls
    total (1 pre-loop + 3 in-loop) -> action_next values N, S, W for the
    three experiences, and actions E, N, S."""
    trainer, agent, _ = _build_trainer(n_episodes=1, terminal_x=3)
    trainer.train()
    fit_experiences = [call[1] for call in agent.calls if call[0] == "fit"]
    actions = [e.action for e in fit_experiences]
    actions_next = [e.action_next for e in fit_experiences]
    assert actions == [ActionGrid.E, ActionGrid.N, ActionGrid.S]
    assert actions_next == [ActionGrid.N, ActionGrid.S, ActionGrid.W]
    # the carry-forward property itself:
    assert actions_next[:-1] == actions[1:]


def test_state_advances_to_s_next_and_the_episode_stops_at_the_terminal_state():
    trainer, agent, dependencies = _build_trainer(n_episodes=1, terminal_x=3)
    trainer.train()
    assert len(dependencies.experiences) == 3
    assert dependencies.experiences[-1].state_next() == StateGrid.of(3, 0)


def test_episode_experience_buffer_is_reset_between_episodes():
    trainer, agent, dependencies = _build_trainer(n_episodes=3, terminal_x=3)
    trainer.train()
    assert len(trainer.recorder.measures_list) == 3
    for pm in trainer.recorder.measures_list:
        assert pm.n_steps == 3


def test_recorder_records_exactly_one_progress_measures_per_episode():
    trainer, agent, dependencies = _build_trainer(n_episodes=4, terminal_x=3)
    trainer.train()
    assert len(trainer.recorder.measures_list) == 4


def test_step_limit_terminates_the_episode_when_the_environment_never_reaches_terminal():
    trainer, agent, dependencies = _build_trainer(
        n_episodes=1, terminal_x=1000,
        trainer_params=_trainer_params(n_episodes=1, n_steps_max=5))
    trainer.train()
    assert len(dependencies.experiences) == 5
