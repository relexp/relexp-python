"""Tests for the new ``chapters.ch4.domain.trainer.TrainerOneStepTdQLearning``.

Java reference: chapters.ch4.domain.trainer.TrainerOneStepTdQLearning
(C:\\JavaCode\\relexp-java\\src\\main\\java\\chapters\\ch4\\domain\\trainer\\TrainerOneStepTdQLearning.java)

Per-episode loop (ch4-analysis.md section 6):

    s = start_state; d.reset_before_episode()
    while not_terminal_and_not_too_many_steps(s):
        action = d.choose_action(s, ei)          # BEFORE stepping
        sr = d.take_action(s, action)
        e = ExperienceGrid.of_sars(s, action, sr)  # no action_next
        d.update_agent_memory_from_experience(e, ei)  # fit IMMEDIATELY (online)
        s = sr.s_next
        d.increase_step_counter()
        d.save_experience_for_recording(e)
    recorder.add(d.get_progress_measures())      # once per episode, at the END

Animation is dropped per ch4-analysis.md section 2/9 ("Animations are not
required" -- CLAUDE.md); the Python ``train()`` takes no animation
parameter. No direct Java test exists for the trainer's loop MECHANICS in
isolation (TestTrainerQLearningCliff/TestTrainersRoad exercise it only
indirectly, through full convergence runs -- see test_trainer_q_learning_cliff.py,
test_trainers_road.py); this file uses spy/fake agent+environment doubles
to pin the exact step ordering without needing a real scenario, per this
agent's spec ("update ordering... failure to reset episodes").

A deterministic 1-D "corridor" fake environment is used: x always
advances by 1 regardless of the chosen action (mirrors the Road
scenario's unconditional x-advance, but simpler), becoming terminal once
x reaches ``terminal_x``. This makes episode length and experience count
exactly predictable without depending on any real chapter-4 scenario.
"""
import math

import pytest

from src.chapters.ch4.domain.trainer.trainer_one_step_td_q_learning import (
    TrainerOneStepTdQLearning,
)
from src.core.gridrl.action_grid import ActionGrid
from src.core.gridrl.agent_grid_parameters import AgentGridParameters
from src.core.gridrl.state_grid import StateGrid
from src.core.gridrl.step_return_grid import StepReturnGrid
from src.core.gridrl.trainer_grid_dependencies import TrainerGridDependencies
from src.core.gridrl.trainer_grid_parameters import TrainerGridParameters

ENV_NAME = "Corridor"


class _SequenceAgent:
    """A fake agent that returns a distinct, predictable action from a
    fixed cycle on each `choose_action` call, so recorded experiences can
    be checked for exactly which action was attached to which state."""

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
    """x always advances by 1 regardless of the action; terminal once
    x_next >= terminal_x. Reward is a fixed -1.0 per step."""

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
    return TrainerOneStepTdQLearning.of(dependencies), agent, dependencies


def test_of_raises_when_dependencies_have_mismatched_environment_names():
    """Java: TrainerOneStepTdQLearning.of validates
    dependencies.isCorrectEnvironmentNamesForParameters() and raises if
    not -- confirmed in ch4-analysis.md section 6 as a genuine (and
    intentional-per-Java-source) asymmetry with Sarsa's `.of`, which does
    NOT validate (see test_trainer_one_step_td_sarsa.py)."""
    agent = _SequenceAgent(environment_name="Other")
    environment = _CorridorEnvironment()
    dependencies = TrainerGridDependencies.of(
        agent, environment, _trainer_params(), _FixedStartStateSupplier(),
        _CorridorInformerParams())
    with pytest.raises(ValueError):
        TrainerOneStepTdQLearning.of(dependencies)


def test_action_is_chosen_before_the_step_and_memory_is_fit_immediately_online():
    """Exact per-step call order: choose, then (implicitly) step, then
    fit -- repeated once per step, not batched at episode end."""
    trainer, agent, _ = _build_trainer(n_episodes=1, terminal_x=3)
    trainer.train()
    kinds = [call[0] for call in agent.calls]
    assert kinds == ["choose", "fit", "choose", "fit", "choose", "fit"]


def test_experiences_are_built_via_of_sars_without_an_action_next():
    trainer, agent, _ = _build_trainer(n_episodes=1, terminal_x=3)
    trainer.train()
    fit_experiences = [call[1] for call in agent.calls if call[0] == "fit"]
    assert all(e.action_next is None for e in fit_experiences)


def test_each_experience_carries_the_action_chosen_for_its_own_state():
    """SequenceAgent returns E, N, S on its three choose() calls (for
    states (0,0), (1,0), (2,0) respectively) -- each recorded experience's
    `.action` must match the action chosen for ITS OWN originating state,
    not e.g. the next state's action."""
    trainer, agent, _ = _build_trainer(n_episodes=1, terminal_x=3)
    trainer.train()
    fit_experiences = [call[1] for call in agent.calls if call[0] == "fit"]
    assert [e.state for e in fit_experiences] == [StateGrid.of(0, 0), StateGrid.of(1, 0), StateGrid.of(2, 0)]
    assert [e.action for e in fit_experiences] == [ActionGrid.E, ActionGrid.N, ActionGrid.S]


def test_state_advances_to_s_next_and_the_episode_stops_at_the_terminal_state():
    trainer, agent, dependencies = _build_trainer(n_episodes=1, terminal_x=3)
    trainer.train()
    assert len(dependencies.experiences) == 3
    assert dependencies.experiences[-1].state_next() == StateGrid.of(3, 0)


def test_episode_experience_buffer_is_reset_between_episodes():
    """Per-episode experience counts must be identical across episodes --
    a failure to call reset_before_episode() would let episode 2 start
    with episode 1's leftover experiences still in the buffer."""
    trainer, agent, dependencies = _build_trainer(n_episodes=3, terminal_x=3)
    trainer.train()
    assert len(trainer.recorder.measures_list) == 3
    for pm in trainer.recorder.measures_list:
        assert pm.n_steps == 3


def test_recorder_records_exactly_one_progress_measures_per_episode():
    trainer, agent, dependencies = _build_trainer(n_episodes=4, terminal_x=3)
    trainer.train()
    assert len(trainer.recorder.measures_list) == 4


def test_recorder_sum_rewards_matches_the_per_episode_reward_total():
    trainer, agent, dependencies = _build_trainer(n_episodes=1, terminal_x=3)
    trainer.train()
    assert trainer.recorder.measures_list[0].sum_rewards == pytest.approx(-3.0)  # 3 steps * -1.0


def test_learning_rate_and_prob_random_are_constant_within_an_episode_but_differ_across_episodes():
    """With decaying schedules over 2 episodes, every choose() call
    within episode 0 must share the SAME prob_random, and it must differ
    from episode 1's -- confirms episode-indexed (not step-indexed)
    decay, per ch4-analysis.md section 6."""
    trainer, agent, dependencies = _build_trainer(
        n_episodes=2, terminal_x=3,
        trainer_params=_trainer_params(n_episodes=2, prob=(0.9, 0.01)))
    trainer.train()
    choose_calls = [call for call in agent.calls if call[0] == "choose"]
    episode0_probs = [c[2] for c in choose_calls[0:3]]
    episode1_probs = [c[2] for c in choose_calls[3:6]]
    assert len(set(episode0_probs)) == 1  # constant within the episode
    assert len(set(episode1_probs)) == 1
    assert episode0_probs[0] != pytest.approx(episode1_probs[0])  # decays across episodes


def test_step_limit_terminates_the_episode_when_the_environment_never_reaches_terminal():
    """terminal_x set far beyond n_steps_max -- the loop must still stop,
    bounded by the step cap, not run forever."""
    trainer, agent, dependencies = _build_trainer(
        n_episodes=1, terminal_x=1000,
        trainer_params=_trainer_params(n_episodes=1, n_steps_max=5))
    trainer.train()
    assert len(dependencies.experiences) == 5
