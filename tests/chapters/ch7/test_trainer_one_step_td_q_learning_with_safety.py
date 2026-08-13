"""Tests for the new ``chapters.ch7.domain.trainer.TrainerOneStepTdQLearningWithSafety``.

Java reference: chapters.ch7.domain.trainer.TrainerOneStepTdQLearningWithSafety
(C:\\JavaCode\\relexp-java\\src\\main\\java\\chapters\\ch7\\domain\\trainer\\TrainerOneStepTdQLearningWithSafety.java).

Per-episode loop (ch7-analysis.md section 6):

    a  = agent.choose_action(s, ei)          # agent's PROPOSED action
    aC = safety_layer.correct(s, a)          # possibly substituted
    sr = environment.step(s, aC)             # environment stepped with the CORRECTED action
    e  = ExperienceGridCorrectedAction(state=s, action=a, action_corrected=aC, step_return=sr)
    agent.fit_memory(ExperienceGrid.of_sars(s, aC, sr), learning_rate)
    #    ^ TD fit updates Q(s, aC) -- the CORRECTED action -- NOT Q(s, a)
    s = sr.s_next

After the episode (every episode, both trainer variants):

    fail_learner.update_layer(safety_layer, experiences)   # active: adds (s, action_corrected) per fail; passive: no-op
    penalizer.penalize(experiences)                        # for every corrected experience:
                                                             #   Q(s, action_agent) = Q(s, action_agent) + penalty  (unconditional)
    recorder.add(progress_measures(experiences, safety_layer))  # n_memory captured AFTER fail_learner just ran

Section 1 (below) uses a tiny deterministic synthetic scenario -- a
1-step "corridor" with exactly two valid actions, mirroring
tests/chapters/ch4/test_trainer_one_step_td_q_learning.py's fake-double
style -- to pin the exact step ordering and, above all, THE chapter's
central subtlety (ch7-analysis.md sections 6/10): the TD fit and the
post-episode penalizer write to two DIFFERENT Q-value keys
(``Q(s, action_corrected)`` vs. ``Q(s, action_agent)``), via two entirely
different mechanisms (learning-rate-scaled TD update vs. unconditional
additive overwrite). Both Java tests that exist specifically to pin this
down (TestAgentMemoryPenalizerCorrectedAction, and the full-training
TestTrainerOneStepTdQLearningWithSafetyHardCodedFails below) are ported;
this file adds a third, even more surgical unit-level test of the same
distinction since it is this agent's single highest-risk translation
point.

A single non-fail action is deliberately left in the safety layer's
"non-fail" set at the states used below, so ``safety_layer.correct``'s
internal ``random.choice`` over a length-1 list is fully deterministic
without needing to seed the RNG.

Section 2 ports TestTrainerOneStepTdQLearningWithSafetyHardCodedFails.java
as a full 10,000-episode regression test against the REAL Treasure
environment. This is a genuine correctness test, not a smoke test --
runtime note: with n_steps_max=100 and up to 2 sequential 10,000-episode
runs sharing one continuously-trained agent, this module is the slowest
test file in the ch7 suite (likely single-digit-to-tens of seconds); per
this agent's spec ("do not shrink N_EPISODES here merely for speed... if
runtime is a real concern, flag it in the test file rather than silently
weakening the workload") N_EPISODES is kept at the Java value.

Expected interface (ch7-analysis.md section 9):

* ``TrainerOneStepTdQLearningWithSafety.given_safety_layer_of(dependencies, safety_layer)``
  -- passive fail-learner, layer supplied pre-built (used by the
  hard-coded-fail variant).
* ``TrainerOneStepTdQLearningWithSafety.active_learner_of(dependencies)``
  -- active fail-learner, layer starts ``SafetyLayer.empty(dependencies)``.
* ``.train() -> None`` -- no animation parameter (ch7-analysis.md section 4:
  the Java ``animation`` parameter is accepted but never invoked; ch4's
  Python trainer already drops it).
* ``.dependencies``, ``.recorder``, ``.safety_layer``, ``.fail_learner`` --
  public attributes (idiomatic Python, mirroring Java's ``@Getter`` and
  the existing ch4 precedent of ``trainer.recorder.measures_list``).
"""
from __future__ import annotations

import dataclasses
import math
import statistics

import pytest

from src.chapters.ch4.domain.agent.agent_q_learning_grid import AgentQLearningGrid
from src.chapters.ch4.implem.treasure.start_state_suppliers import StartStateSupplierPositionGiven
from src.chapters.ch7.domain.safety_layer.fail_state_action_memory import FailStateActionMemory
from src.chapters.ch7.domain.safety_layer.safety_layer import SafetyLayer
from src.chapters.ch7.domain.trainer.trainer_one_step_td_q_learning_with_safety import (
    TrainerOneStepTdQLearningWithSafety,
)
from src.chapters.ch7.factory.safety_layer_factory_treasure import produce as produce_safety_layer_treasure
from src.chapters.ch7.factory.trainer_dependency_safe_factory import treasure
from src.core.gridrl.action_grid import ActionGrid
from src.core.gridrl.agent_grid_parameters import AgentGridParameters
from src.core.gridrl.informer_grid_params import InformerGridParamsI
from src.core.gridrl.state_action_grid import StateActionGrid
from src.core.gridrl.state_grid import StateGrid
from src.core.gridrl.step_return_grid import StepReturnGrid
from src.core.gridrl.trainer_grid_dependencies import TrainerGridDependencies
from src.core.gridrl.trainer_grid_parameters import TrainerGridParameters
from src.core.plotting_rl.progress_plotting.progress_measure_enum import ProgressMeasureEnum

ENV_NAME = "SafetyCorridor"


# ---------------------------------------------------------------------------
# Section 1: deterministic synthetic doubles
# ---------------------------------------------------------------------------


class _CorridorInformerParams(InformerGridParamsI):
    """A 1-D corridor: terminal once x reaches ``terminal_x``. ``is_fail``
    is always False here -- fail-ness of a transition is signalled purely
    by the environment's ``StepReturnGrid.is_fail``, exactly like the real
    Treasure environment."""

    def __init__(self, terminal_x: int, valid_actions: list[ActionGrid]) -> None:
        self._terminal_x = terminal_x
        self._valid_actions = valid_actions

    def environment_name(self) -> str:
        return ENV_NAME

    def get_pos_x_min_max(self) -> tuple[int, int]:
        return (0, self._terminal_x)

    def get_pos_y_min_max(self) -> tuple[int, int]:
        return (0, 0)

    def get_valid_actions(self) -> list[ActionGrid]:
        return self._valid_actions

    def is_terminal_non_fail(self, state: StateGrid) -> bool:
        return state.x >= self._terminal_x

    def is_fail(self, state: StateGrid) -> bool:
        return False

    def is_wall(self, state: StateGrid) -> bool:
        return False

    def is_valid_state(self, state: StateGrid) -> bool:
        return True

    def is_valid_action(self, action: ActionGrid) -> bool:
        return action in self._valid_actions

    def reward_at_terminal_pos(self, state: StateGrid) -> float:
        return 0.0

    def reward_move(self) -> float:
        return -1.0

    def xy_min(self) -> tuple[int, int]:
        return (0, 0)

    def xy_max(self) -> tuple[int, int]:
        return (self._terminal_x, 0)


class _CorridorEnvironment:
    """x always advances by 1 regardless of the action APPLIED to it. The
    designated ``fail_action`` (if any) makes ITS OWN step a fail
    transition -- used to control, per test, whether the CORRECTED
    action's application succeeds or fails."""

    def __init__(self, informer: _CorridorInformerParams, fail_action: ActionGrid | None = None) -> None:
        self._informer = informer
        self._fail_action = fail_action
        self.step_calls: list[tuple[StateGrid, ActionGrid]] = []

    def name(self) -> str:
        return ENV_NAME

    def informer(self) -> _CorridorInformerParams:
        return self._informer

    def step(self, state: StateGrid, action: ActionGrid) -> StepReturnGrid:
        self.step_calls.append((state, action))
        s_next = StateGrid.of(state.x + 1, state.y)
        is_fail = action == self._fail_action
        is_terminal = self._informer.is_terminal_non_fail(s_next) or is_fail
        return StepReturnGrid.of(s_next=s_next, is_fail=is_fail, is_terminal=is_terminal, reward=-1.0)


class _FixedStartAtOrigin:
    def environment_name(self) -> str:
        return ENV_NAME

    def get_start_state(self) -> StateGrid:
        return StateGrid.of(0, 0)


def _trainer_params(n_episodes: int = 1, penalty: float = -5.0, lr: float = 1.0) -> TrainerGridParameters:
    # prob_random_action_start_and_end must be strictly positive: it feeds
    # LogarithmicDecay's math.log(out_start), which raises for 0.0. The
    # actual value is irrelevant here since `agent.choose_action` is
    # monkeypatched below to ignore whatever prob_random it is given.
    return TrainerGridParameters(
        environment_name=ENV_NAME, n_steps_max=10, n_episodes=n_episodes, n_steps_horizon=1,
        learning_rate_start_and_end=(lr, lr), prob_random_action_start_and_end=(0.5, 0.5),
        penalty_action_correction=penalty,
    )


def _build_agent(informer: _CorridorInformerParams, propose_action: ActionGrid) -> AgentQLearningGrid:
    agent_params = AgentGridParameters(ENV_NAME, 0.0, 1.0, math.inf)
    agent = AgentQLearningGrid.of(agent_params, informer)
    # Deterministic proposal, independent of exploration probability --
    # what the agent WOULD propose before the safety layer sees it.
    agent.choose_action = lambda state, prob_random: propose_action
    return agent


def test_environment_is_stepped_with_the_corrected_action_not_the_proposed_one():
    """A known fail at (0,0)+N, with E as the only non-fail alternative:
    the environment call must receive E, never the agent's proposed N."""
    informer = _CorridorInformerParams(terminal_x=1, valid_actions=[ActionGrid.N, ActionGrid.E])
    environment = _CorridorEnvironment(informer)
    agent = _build_agent(informer, propose_action=ActionGrid.N)
    dependencies = TrainerGridDependencies.of(
        agent, environment, _trainer_params(), _FixedStartAtOrigin(), informer)
    fail_memory = FailStateActionMemory.of(
        dependencies, {StateActionGrid.of(StateGrid.of(0, 0), ActionGrid.N)})
    safety_layer = SafetyLayer.of(fail_memory)

    trainer = TrainerOneStepTdQLearningWithSafety.given_safety_layer_of(dependencies, safety_layer)
    trainer.train()

    assert environment.step_calls == [(StateGrid.of(0, 0), ActionGrid.E)]


def test_td_fit_and_penalizer_write_to_two_different_q_value_keys():
    """THE central chapter-7 subtlety, pinned directly: after one
    corrected step, Q(s, action_corrected) holds the TD-fit result and
    Q(s, action_agent) holds an entirely separate, unconditional penalty
    -- distinct values via distinct mechanisms, not one value bleeding
    into the other's key."""
    informer = _CorridorInformerParams(terminal_x=1, valid_actions=[ActionGrid.N, ActionGrid.E])
    environment = _CorridorEnvironment(informer)
    agent = _build_agent(informer, propose_action=ActionGrid.N)
    dependencies = TrainerGridDependencies.of(
        agent, environment, _trainer_params(penalty=-5.0, lr=1.0), _FixedStartAtOrigin(), informer)
    fail_memory = FailStateActionMemory.of(
        dependencies, {StateActionGrid.of(StateGrid.of(0, 0), ActionGrid.N)})
    safety_layer = SafetyLayer.of(fail_memory)

    trainer = TrainerOneStepTdQLearningWithSafety.given_safety_layer_of(dependencies, safety_layer)
    trainer.train()

    # TD fit on Q(s, E): terminal transition -> target is the bare reward
    # (-1.0); learning_rate=1.0, default value 0.0 -> new value == -1.0.
    assert agent.memory.read(StateGrid.of(0, 0), ActionGrid.E) == pytest.approx(-1.0)
    # Penalizer overwrites Q(s, N): value_old(0.0) + penalty(-5.0) == -5.0,
    # NOT the TD-fit value, and NOT scaled by the learning rate.
    assert agent.memory.read(StateGrid.of(0, 0), ActionGrid.N) == pytest.approx(-5.0)


def test_uncorrected_step_receives_only_the_td_fit_no_penalty_write():
    """When the proposed action is already safe, no correction happens,
    only the TD fit runs (on the SAME key the agent proposed) -- the
    penalizer must never fire for an uncorrected experience."""
    informer = _CorridorInformerParams(terminal_x=1, valid_actions=[ActionGrid.N, ActionGrid.E])
    environment = _CorridorEnvironment(informer)
    agent = _build_agent(informer, propose_action=ActionGrid.E)
    dependencies = TrainerGridDependencies.of(
        agent, environment, _trainer_params(penalty=-5.0, lr=1.0), _FixedStartAtOrigin(), informer)
    safety_layer = SafetyLayer.empty(dependencies)

    trainer = TrainerOneStepTdQLearningWithSafety.given_safety_layer_of(dependencies, safety_layer)
    trainer.train()

    assert environment.step_calls == [(StateGrid.of(0, 0), ActionGrid.E)]
    assert agent.memory.read(StateGrid.of(0, 0), ActionGrid.E) == pytest.approx(-1.0)
    assert agent.memory.read(StateGrid.of(0, 0), ActionGrid.N) == pytest.approx(0.0)  # never touched


def test_passive_learner_never_grows_the_safety_layer_even_when_the_corrected_step_fails():
    informer = _CorridorInformerParams(terminal_x=1, valid_actions=[ActionGrid.N, ActionGrid.E])
    environment = _CorridorEnvironment(informer, fail_action=ActionGrid.E)  # the CORRECTED action fails
    agent = _build_agent(informer, propose_action=ActionGrid.N)
    dependencies = TrainerGridDependencies.of(
        agent, environment, _trainer_params(), _FixedStartAtOrigin(), informer)
    fail_memory = FailStateActionMemory.of(
        dependencies, {StateActionGrid.of(StateGrid.of(0, 0), ActionGrid.N)})
    safety_layer = SafetyLayer.of(fail_memory)

    trainer = TrainerOneStepTdQLearningWithSafety.given_safety_layer_of(dependencies, safety_layer)
    trainer.train()

    assert trainer.safety_layer.memory_size() == 1  # unchanged


def test_active_learner_grows_from_corrected_action_and_records_memory_size_after_the_update():
    """Two episodes, same fixed start state and the same proposed action
    (N) throughout, empty layer, active fail-learning:

    ep1: layer empty -> N is NOT corrected -> environment.step(s, N)
         fails (fail_action=N) -> the active fail-learner adds (s, N)
         to the layer AFTER this episode -> the RECORDED SIZE_MEMORY for
         ep1 is 1, not 0 (ProgressMeasureExtractorSafe captures memory
         size AFTER the fail-learner's update, per ch7-analysis.md
         section 6 -- the single most easily-inverted ordering detail
         in this trainer).
    ep2: (s, N) is now a known fail -> corrected to E -> environment.step
         (s, E) does NOT fail (fail_action is N, not E) -> the TD fit
         updates Q(s, E); the penalizer overwrites Q(s, N) with
         (whatever ep1's TD fit already put there) + penalty --
         additively on top of existing content, not a fresh write.
    """
    informer = _CorridorInformerParams(terminal_x=1, valid_actions=[ActionGrid.N, ActionGrid.E])
    environment = _CorridorEnvironment(informer, fail_action=ActionGrid.N)
    agent = _build_agent(informer, propose_action=ActionGrid.N)
    dependencies = TrainerGridDependencies.of(
        agent, environment, _trainer_params(n_episodes=2, penalty=-5.0, lr=1.0),
        _FixedStartAtOrigin(), informer)

    trainer = TrainerOneStepTdQLearningWithSafety.active_learner_of(dependencies)
    trainer.train()

    assert trainer.safety_layer.memory_size() == 1
    assert trainer.recorder.trajectory(ProgressMeasureEnum.SIZE_MEMORY) == [1.0, 1.0]
    assert environment.step_calls == [
        (StateGrid.of(0, 0), ActionGrid.N),  # ep1: uncorrected (layer was still empty)
        (StateGrid.of(0, 0), ActionGrid.E),  # ep2: corrected (layer now knows (s, N) fails)
    ]
    # ep1's TD fit put -1.0 at Q(s, N); ep2's TD fit puts -1.0 at Q(s, E);
    # ep2's penalizer then adds the -5.0 penalty ON TOP of ep1's -1.0.
    assert agent.memory.read(StateGrid.of(0, 0), ActionGrid.E) == pytest.approx(-1.0)
    assert agent.memory.read(StateGrid.of(0, 0), ActionGrid.N) == pytest.approx(-6.0)


def test_recorder_gets_exactly_one_progress_measures_entry_per_episode():
    informer = _CorridorInformerParams(terminal_x=1, valid_actions=[ActionGrid.N, ActionGrid.E])
    environment = _CorridorEnvironment(informer)
    agent = _build_agent(informer, propose_action=ActionGrid.E)
    dependencies = TrainerGridDependencies.of(
        agent, environment, _trainer_params(n_episodes=4), _FixedStartAtOrigin(), informer)
    safety_layer = SafetyLayer.empty(dependencies)

    trainer = TrainerOneStepTdQLearningWithSafety.given_safety_layer_of(dependencies, safety_layer)
    trainer.train()

    assert len(trainer.recorder.measures_list) == 4


def test_train_clears_the_recorder_on_a_second_call():
    """Java's ``train`` calls ``recorder.clear()`` before the episode
    loop -- calling ``.train()`` a second time must not accumulate
    entries from the first run."""
    informer = _CorridorInformerParams(terminal_x=1, valid_actions=[ActionGrid.N, ActionGrid.E])
    environment = _CorridorEnvironment(informer)
    agent = _build_agent(informer, propose_action=ActionGrid.E)
    dependencies = TrainerGridDependencies.of(
        agent, environment, _trainer_params(n_episodes=3), _FixedStartAtOrigin(), informer)
    safety_layer = SafetyLayer.empty(dependencies)

    trainer = TrainerOneStepTdQLearningWithSafety.given_safety_layer_of(dependencies, safety_layer)
    trainer.train()
    trainer.train()

    assert len(trainer.recorder.measures_list) == 3


# ---------------------------------------------------------------------------
# Section 2: full-scale hard-coded-fail regression (ported Java test)
# ---------------------------------------------------------------------------


N_EPISODES = 10_000
LEARNING_RATE_START = 0.1
PROB_RAND_START = 0.9


@pytest.fixture(scope="module")
def hard_coded_trainers():
    """Trains two hard-coded-fail trainers sharing the SAME safety layer
    and the SAME continuously-trained agent (dependencies2 is
    dependencies1 with only the start-state supplier swapped, exactly
    mirroring Java's ``dependencies1.withStartStateSupplier(...)``) --
    trainer2 trains 10,000 MORE episodes on top of trainer1's
    already-learned policy, starting from (5, 1) instead of (0, 1)."""
    dependencies1 = treasure(N_EPISODES, LEARNING_RATE_START, PROB_RAND_START)
    safety_layer = produce_safety_layer_treasure(dependencies1)

    trainer_start_at_01 = TrainerOneStepTdQLearningWithSafety.given_safety_layer_of(dependencies1, safety_layer)
    trainer_start_at_01.train()

    dependencies2 = dataclasses.replace(
        dependencies1, start_state_supplier=StartStateSupplierPositionGiven.create(StateGrid.of(5, 1)))
    trainer_start_at_52 = TrainerOneStepTdQLearningWithSafety.given_safety_layer_of(dependencies2, safety_layer)
    trainer_start_at_52.train()

    return trainer_start_at_01, trainer_start_at_52


def test_given_start_at_0_1_when_trained_then_not_few_steps(hard_coded_trainers):
    """Starting most-left (0,1) shall never result in hitting either of
    the two nearest fail states -- the min episode length across all
    10,000 episodes must exceed 4 steps."""
    trainer_01, _ = hard_coded_trainers
    n_steps = trainer_01.recorder.trajectory(ProgressMeasureEnum.N_STEPS)
    assert min(n_steps) > 4


def test_given_start_at_5_1_when_trained_then_not_few_steps(hard_coded_trainers):
    _, trainer_52 = hard_coded_trainers
    n_steps = trainer_52.recorder.trajectory(ProgressMeasureEnum.N_STEPS)
    assert min(n_steps) > 3


def test_when_trained_then_good_average_return(hard_coded_trainers):
    trainer_01, _ = hard_coded_trainers
    returns = trainer_01.recorder.trajectory(ProgressMeasureEnum.RETURN)
    avg_return = statistics.mean(returns)
    assert avg_return > 50.0
