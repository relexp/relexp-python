# relexp-python — Codebase Overview

## Overview

`relexp-python` is the companion code for the book *"Reinforcement Learning Explained"* (`README.md:2`). It implements a progression of RL algorithms — from tabular Q-learning/SARSA and Monte Carlo policy evaluation through function approximation (radial basis networks, dense neural nets) to Monte Carlo Tree Search and model-based planning — organized one chapter package per book chapter (`ch2` through `ch14`).

The codebase is a documented **Java-to-Python port**: several modules explicitly note which Java semantics they preserve or intentionally drop (e.g. `src/core/nextlevelrl/radial_basis/rbf_network.py:10-12`, `src/chapters/ch13/domain/tree/node.py:1-12`). This explains a handful of non-Pythonic design choices called out below.

There is no single application entry point. Each chapter is run independently via a script under `run/chNN/runner_*.py`, e.g.:

```
python -m run.ch4.runner_trainer_treasure
```

## Architecture

The repository has four top-level parts:

- **`src/core`** — the shared RL framework, reused across chapters.
- **`src/chapters/chNN`** — one package per book chapter, each implementing that chapter's specific agents/environments against the `core` interfaces.
- **`run/chNN`** — thin entry-point scripts, one per experiment/plot in the book.
- **`tests/`** — mirrors `src` 1:1, plus a `test_runner_smoke.py` per chapter that exercises its runner end-to-end.

### `src/core`

- `gridrl` — Protocol-based interfaces (`AgentGridI`, `EnvironmentGridI`, `TrainerGridI`, `src/core/gridrl/agent_grid.py`, `environment_grid.py`, `trainer_grid_i.py`) plus the dataclasses (`StateGrid`, `ActionGrid`, `ExperienceGrid`, `StepReturnGrid`) that tabular grid-world RL (chapters 3–7) is built from. Chapter 8 (parking) is also tabular but does **not** use `gridrl` — it has its own fully parallel, non-`gridrl` classes (`src/chapters/ch8/domain/...`).
- `nextlevelrl` — function-approximation building blocks used once chapters move past tabular memory: RBF networks (`radial_basis/`), a dense neural net (`neural/dense_network.py`), and policy-gradient math (`gradient/`).
- `plotting_rl` — shared training-progress recording/plotting (`progress_plotting/`), used by nearly every chapter's trainer.
- `gadget` / `learninggadgets` / `learningutils` — small reusable pieces: learning-rate/exploration decay schedules, moving averages, softmax, timers, train-data containers.

### `src/chapters/chNN`

Each chapter package repeats the same internal layering:

- `domain/` — the chapter's agent/trainer logic, implementing the `core` Protocols.
- `implem/` (or per-scenario subfolders, e.g. `treasure/`, `cliff_walk/`, `jumper/`, `pong/`) — concrete environments/scenarios. Naming and nesting vary by chapter: chapter 2 uses `impl/` instead of `implem/`, and chapters 10, 12, and 13 nest a full `domain/factory/plotting` layering per scenario under the chapter (e.g. `ch10/bandit/domain/...`, `ch10/cannon/domain/...`, `ch12/domain/inv_pendulum/...`) rather than one flat chapter-level `domain/`.
- `factory/` — plain `produce_*` functions that assemble a fully-wired object graph (parameters → agent → environment → trainer), acting as this codebase's dependency injection.
- `plotting/` — chapter-specific plotters built on `core.plotting_rl`.

Chapters 13 and 14 introduce a second, unrelated abstraction family (not built on `gridrl`): a Monte Carlo Tree Search engine (`src/chapters/ch13/domain/searcher/`, `tree/`), whose `Node`/`Searcher` classes are parameterized over generic state/action types (`Generic[S, A]`), and a rollout-based `Planner` (`src/chapters/ch14/domain/planner/`), which is untyped itself but works with chapter-14 domain types (`Experience`, `StepReturn`) that are `Generic[S, A]`.

### Control flow

A typical run (e.g. `run/ch4/runner_trainer_treasure.py:24-38`):

1. The runner calls a chapter factory's `produce_dependencies()` to build parameters, environment, agent, and a `TrainerGridDependencies` bundle (`src/chapters/ch4/implem/treasure/factory/treasure_runner_factory.py:58-76`).
2. `produce_trainers()` wraps that bundle in a `Trainer` (e.g. `TrainerOneStepTdQLearning`), which validates that all dependencies reference the same environment name (`src/chapters/ch4/domain/trainer/trainer_one_step_td_q_learning.py:21-25`).
3. `trainer.train()` runs, once per episode: an inner step-loop that chooses an action, steps the environment, and fits agent memory on each step; once the episode ends, progress is recorded once via `TrainerGridDependencies` (`src/core/gridrl/trainer_grid_dependencies.py`), which centralizes state, decay schedules, and the episode's experience buffer.
4. The runner hands the recorder to a `plotting` module to render and save figures, then optionally shows them.

### Patterns and structural notes

- **Structural typing over inheritance** — interfaces are `typing.Protocol` classes (suffixed `*I`), so implementations don't need to subclass anything; there's no runtime enforcement of the contract.
- **Factories instead of a DI framework** — every chapter's `factory/` package is a set of plain functions that build and return ready-to-use object graphs.
- **Parallel, self-contained chapters** — this is a monorepo of largely independent chapter implementations sharing one `core/` framework, not a single layered application. Duplication across chapters (e.g. similarly-shaped `start_state_suppliers.py` or `factory/` modules) is intentional: each chapter is meant to stand alone for the book's readers, not to be DRY against the others.
- **Coupling hotspot** — `core/gridrl` is imported by essentially every chapter from 3 through 7 (chapter 8 has its own parallel, non-`gridrl` implementation); a change there has the broadest blast radius in the codebase.
- **Undeclared dependency** — `numpy` is imported under `src/` but is not listed in `pyproject.toml` (only `matplotlib` is declared, plus `pytest` as a dev dependency).

## Key modules

- **`TrainerGridDependencies`** (`src/core/gridrl/trainer_grid_dependencies.py`) — the stateful bundle driven by chapters 4 and 7's one-step TD trainers: wraps agent/environment/parameters/start-state-supplier plus derived decay schedules, step/episode counters, and the current episode's experience buffer. Most trainer logic is really method calls on this object. Chapters 5, 6, and 8 each have their own separate dependency-bundle classes rather than sharing this one.
- **`TrainerOneStepTdQLearning`** (`src/chapters/ch4/domain/trainer/trainer_one_step_td_q_learning.py`) — one-step TD/Q-learning episode loop; updates agent memory online (immediately after each step, not batched at episode end).
- **`AgentQLearningGrid`** (`src/chapters/ch4/domain/agent/agent_q_learning_grid.py`) — off-policy: bootstraps its TD target off the *max* value over next-state actions, independent of which action is actually chosen next (contrast with the SARSA agent variant in the same chapter, which bootstraps on-policy).
- **`RecorderProgressMeasures`** (`src/core/plotting_rl/progress_plotting/recorder_progress_measures.py`) — accumulates one `ProgressMeasures` snapshot per episode; `trajectory(measure)` is the single extraction point all plotting code pulls series through, keyed by a `ProgressMeasureEnum` → lambda table.
- **`RbfNetwork`** (`src/core/nextlevelrl/radial_basis/rbf_network.py`) — batch-gradient-descent function approximator. Non-obvious: `fit()` uses the *entire* supplied `TrainData` for every one of its `n_fits` inner steps (no internal mini-batching, unlike the linear fitter in `ch9`), and TD errors are clipped before being used to update weights.
- **`Searcher`** (`src/chapters/ch13/domain/searcher/searcher.py`) — the MCTS main loop: traverse via UCT while nodes are fully expanded, expand one node, simulate a rollout, then backpropagate — unconditionally, every iteration, even when expand/simulate were skipped because traversal alone hit a terminal node.
- **`Node`** (`src/chapters/ch13/domain/tree/node.py`) — an MCTS tree node. `state()` returns the node's *post*-transition state, never pre-transition. `__eq__` compares `name` + `experience`, but `__hash__` uses `experience` alone (nodes are used as dict keys during selection) — a deliberate carry-over from the Java original, per the module docstring.
- **`Planner`** (`src/chapters/ch14/domain/planner/planner.py`) — two-phase rollout planning: a first pass runs a fixed number of rollouts; only if *every* rollout in that pass failed does a second, wall-clock-time-bounded pass run, hoping to find any non-failing rollout.

## Dependencies

Declared in `pyproject.toml`: `matplotlib` (runtime), `pytest` (dev). `numpy` is used throughout `src/` but is currently undeclared — see the note above.

## Running & Testing

- Run any experiment directly as a module, e.g. `python -m run.ch4.runner_trainer_treasure` (see each script under `run/chNN/` for its own invocation comment).
- Tests live under `tests/`, mirroring `src/chapters` and `src/core` package-for-package. Each chapter also has a `test_runner_smoke.py` that runs its `run/chNN` entry point end-to-end.
- `pyproject.toml` sets `pythonpath = ["."]` for pytest, so tests import via the `src.` / `run.` package roots from the repo root.
