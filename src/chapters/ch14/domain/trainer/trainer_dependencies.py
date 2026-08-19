"""The dependency bundle a ``Trainer`` (or a test) needs: settings,
environment, the training-time planner, the long memory, the replay
buffer + mini-batch adapter, the ball-hit-floor calculator, episode/step
counters, and a timer.

``step`` accepts either a ``PlanningStatus`` (the planner's result, from
which the FIRST chosen action is taken -- the normal training/executor
path) or a raw action directly (a convenience used by a few tests that
want to step the environment without going through a planner), mirroring
Java's two ``step`` overloads via a single duck-typed method.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, List

from src.chapters.ch14.domain.environment.experience import Experience
from src.chapters.ch14.domain.planner.planning_status import PlanningStatus
from src.chapters.ch14.domain.settings.trainer_settings import TrainerSettings
from src.core.gadget.cond.counter import Counter
from src.core.gadget.timer.cpu_timer import CpuTimer


@dataclass
class TrainerDependencies:
    trainer_settings: TrainerSettings
    env_settings: object
    environment: object
    state_supplier: Callable[[], object]
    planner: object
    long_memory: object
    replay_buffer: object
    mini_batch_adapter: object
    time_to_hit_calculator: object
    epis_counter: Counter
    step_counter: Counter
    timer: CpuTimer

    def validate(self) -> None:
        settings = self.trainer_settings
        if not settings.max_episodes > 0:
            raise ValueError("max_episodes should be > 0")
        if not settings.max_size_replay_buffer > settings.max_episodes * settings.max_steps_per_episode:
            raise ValueError("replay_buffer size should be > max_episodes * max_steps_per_episode")

    def get_start_state(self):
        return self.state_supplier()

    def plan(self, state) -> PlanningStatus:
        return self.planner.plan(lambda: state, self.long_memory)

    def step(self, s, action_or_plan_res):
        action = action_or_plan_res.first_action() if isinstance(action_or_plan_res, PlanningStatus) else action_or_plan_res
        return self.environment.step(s, action)

    def sample_mini_batch(self) -> List:
        return self.replay_buffer.sample_mini_batch()

    def fit_long_memory(self, mb: List) -> None:
        training_data = self.mini_batch_adapter.adapt(mb)
        self.long_memory.fit(training_data)

    def add_experience(self, s, plan_res: PlanningStatus, sr) -> None:
        self.replay_buffer.add(Experience.of(s, plan_res.first_action(), sr))

    def maybe_delete_old_experience(self) -> None:
        self.replay_buffer.maybe_delete_old_experience()
