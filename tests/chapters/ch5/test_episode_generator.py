"""Tests for ``domain.episode_generator.episode_generator.EpisodeGenerator``.

Java reference: chapters.ch5.domain.episode_generator.EpisodeGenerator
(C:\\JavaCode\\relexp-java\\src\\main\\java\\chapters\\ch5\\domain\\episode_generator\\EpisodeGenerator.java)

No Java test exists for this class; added per this agent's spec ("state
transitions... failure to reset episodes") since it is the shared engine
that every one of the three ch5 implementations (walk/dice/splitting)
runs through, and getting its stepping/looping wrong would silently
corrupt every downstream MC evaluation. Java:

    generate(stateStart):
        experiences = []
        state = stateStart
        do:
            action = policy.chooseAction(state)
            sr = environment.step(state, action)
            experiences.add(ExperienceMc.of(state, action, sr))
            state = sr.sNext()          # <-- next call's `state` MUST be sr.sNext(),
            isTerminal = sr.isTerminal() #     never `state` itself (a classic
        while (!isTerminal)               #     current-vs-next-state translation bug)
        return experiences

No step cap (ch5-analysis.md section 6/10): loops until `isTerminal`,
with no maximum-iteration guard. Not tested here directly (would hang a
non-terminating fixture on purpose), but the terminating fixture below
does confirm the loop stops exactly at the environment's own terminal
signal, not after a fixed number of steps baked into the generator.

A minimal counting environment/policy test double stands in for a real
Walk/Dice/Splitting environment so the recorded `state` sequence can be
hand-verified exactly (states are plain ints here -- StateMcI/ActionMcI
are duck-typed per ch5-analysis.md section 2, so no concrete Walk/Dice
type is needed to exercise this domain-level class in isolation).
"""
from src.chapters.ch5.domain.environment.environment_mc import StepReturnMc
from src.chapters.ch5.domain.episode_generator.episode_generator import (
    EpisodeGenerator,
)


class _CountingEnvironment:
    """step(state, action) -> state+1, terminal once state+1 >= 3."""

    def step(self, state, action):
        s_next = state + 1
        is_terminal = s_next >= 3
        return StepReturnMc.of(
            s_next=s_next, is_fail=False, is_terminal=is_terminal, reward=float(s_next)
        )


class _FixedActionPolicy:
    def choose_action(self, state):
        return "go"


class _NeverTerminatesAfterOneStep:
    """A policy/environment pair whose FIRST step is already terminal --
    used to confirm a one-step episode is handled without an extra
    iteration."""

    def step(self, state, action):
        return StepReturnMc.of(s_next=state, is_fail=False, is_terminal=True, reward=99.0)


def test_generate_stops_exactly_when_the_environment_reports_terminal():
    generator = EpisodeGenerator.of(_CountingEnvironment(), _FixedActionPolicy())
    experiences = generator.generate(0)
    assert len(experiences) == 3


def test_generate_uses_the_next_state_not_the_current_state_for_each_subsequent_step():
    """The core "current vs. next state" bug this test is designed to
    catch: if a translation mistakenly re-used `state` instead of
    `sr.s_next` to drive the loop, every experience's `.state` would be
    the SAME starting state repeated, and the episode would never
    progress toward termination (or would terminate after the wrong
    number of steps)."""
    generator = EpisodeGenerator.of(_CountingEnvironment(), _FixedActionPolicy())
    experiences = generator.generate(0)
    recorded_states = [exp.state for exp in experiences]
    assert recorded_states == [0, 1, 2]


def test_generate_records_the_rewards_and_terminal_flags_from_each_step():
    generator = EpisodeGenerator.of(_CountingEnvironment(), _FixedActionPolicy())
    experiences = generator.generate(0)
    rewards = [exp.step_return.reward for exp in experiences]
    terminals = [exp.step_return.is_terminal for exp in experiences]
    assert rewards == [1.0, 2.0, 3.0]
    assert terminals == [False, False, True]


def test_generate_records_the_action_chosen_at_each_step():
    generator = EpisodeGenerator.of(_CountingEnvironment(), _FixedActionPolicy())
    experiences = generator.generate(0)
    assert all(exp.action == "go" for exp in experiences)


def test_generate_handles_an_episode_that_terminates_on_the_first_step():
    generator = EpisodeGenerator.of(_NeverTerminatesAfterOneStep(), _FixedActionPolicy())
    experiences = generator.generate("start")
    assert len(experiences) == 1
    assert experiences[0].state == "start"
    assert experiences[0].step_return.is_terminal is True


def test_generate_starting_from_a_different_state_start_shifts_the_whole_sequence():
    generator = EpisodeGenerator.of(_CountingEnvironment(), _FixedActionPolicy())
    experiences = generator.generate(1)
    recorded_states = [exp.state for exp in experiences]
    assert recorded_states == [1, 2]
