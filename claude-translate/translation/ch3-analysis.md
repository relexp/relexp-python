# Chapter 3 Analysis (Java -> Python)

Analysis only. No Python or Java files were created or modified.

## 1. Chapter purpose

Chapter 3 introduces **policy evaluation with a decaying learning rate**,
using a small "splitting path" grid world: a corridor that forks at one
state (the "split" state) into two possible branches, only one of which
leads to a rewarding goal. A fixed policy (optimal or random) is evaluated,
not learned/improved: for `nFits` iterations the code samples a random
start state, takes one step under the fixed policy, forms a one-step
TD-style target (`discount * V(s') + reward`), and fits a tabular
state-value memory `V(s)` toward that target using a learning rate that
decays logarithmically over the run. The chapter also has a small
standalone example (`RunnerLogarithmicDecay`) that just visualizes the
decay schedule itself, independent of any environment.

RL concepts demonstrated: policy evaluation (prediction, not control),
tabular state-value functions, TD(0)-style bootstrapped targets,
decaying learning rate schedules, deterministic vs. stochastic fixed
policies, grid-world state/action/reward mechanics.

## 2. Relevant Java files

CHAPTER (`src/main/java/chapters/ch3`):

| File | Classification | Role |
|---|---|---|
| `implem/splitting_path_problem/EnvironmentParametersSplitting.java` | CHAPTER (record) | Grid bounds, valid actions, wall/goal/fail/split state sets, reward function at goal, move reward |
| `implem/splitting_path_problem/InformerSplitting.java` | CHAPTER | Implements `core.gridrl.InformerGridParamsI`; answers wall/terminal/valid/split-point/reward queries from `EnvironmentParametersSplitting` |
| `implem/splitting_path_problem/EnvironmentSplittingPath.java` | CHAPTER | Implements `core.gridrl.EnvironmentGridI`; `step(state, action)` -> next state + reward + terminal/fail flags |
| `implem/splitting_path_problem/StartStateSupplierGridRandomSplitting.java` | CHAPTER | Implements `core.gridrl.StartStateSupplierGridI`; picks a uniformly random state from all non-wall states (including the split state) as episode start. **Wired into the runner.** |
| `implem/splitting_path_problem/StartStateSupplierGridMostLeftSplitting.java` | CHAPTER | Alternative start-state supplier: fixed state `(0,1)`. Present but **not used** by the runner (a code comment there explicitly says using it "will not work, only fitted from start state") |
| `implem/splitting_path_problem/EvaluatorDependencies.java` | CHAPTER (record) | Bundles environment, memory, `nFits`, learning-rate schedule, discount factor, start-state supplier, and a mutable `errorList` |
| `implem/splitting_path_problem/PolicyEvaluatorSplittingPath.java` | CHAPTER | The evaluation loop itself (see section 6) |
| `policies/SplittingPathPolicyI.java` | CHAPTER | One-method interface: `chooseAction(StateGrid) -> ActionGrid` |
| `policies/SplittingPathPolicyOptimal.java` | CHAPTER | Deterministic policy: East everywhere, North at the split state |
| `policies/SplittingPathPolicyRandom.java` | CHAPTER | East everywhere except at the split state, where North/South are chosen with 50/50 probability |
| `factory/EnvironmentParametersSplittingFactory.java` | CHAPTER/FACTORY | Builds the concrete 6x3 grid parameters for this chapter (see section 6) |
| `factory/EvaluatorDependenciesFactory.java` | CHAPTER/FACTORY | Assembles a full `EvaluatorDependencies` (env, zero-init memory, random start-state supplier, `LogarithmicDecay(0.01, 0.01, nFits)`, discount `1.0`) |
| `factory/StateValueMemoryPlotterFactory.java` | CHAPTER/FACTORY | Builds a `StateValueMemoryPlotter` from parameters + fitted memory |
| `plotting/StateValueMemoryPlotter.java` | PLOTTING | Turns fitted `StateValueMemoryGrid` into a text-annotated heat map |
| `domain/info.md` | (note only) | States that the real domain interfaces (`EnvironmentGridI`, `StartStateSupplierGridI`) live in `core`, not in a chapter-local `domain` package |

RUNNER (`src/run/java/ch3`):

| File | Role |
|---|---|
| `RunnerPolicyEvaluatorSplittingPath.java` | Main end-to-end example |
| `RunnerLogarithmicDecay.java` | Standalone decay-schedule visualization |

TEST (`src/test/java/chapters/ch3`):

| File | Covers |
|---|---|
| `TestEnvironmentSplittingPath.java` | `EnvironmentSplittingPath.step` transitions/rewards/terminal flags from several start positions |
| `TestSplittingPathPolicyOptimal.java` | Optimal policy action choice at non-split and split states |
| `TestSplittingPathPolicyRandom.java` | Random policy action choice at non-split (always East) and split (North or South) states |
| `TestStateValueMemoryGrid.java` | `core.gridrl.StateValueMemoryGrid` behavior (constructor default, read, write, fit) — a **CORE** test placed in the ch3 package |
| `TestTabularMemory.java` | Actually tests **chapter 2** classes (`chapters.ch2.domain.fitting.TabularMemory`, `FittingParametersFactory`) — misplaced in the ch3 test package; not chapter-3 material, already covered by chapter 2's translation |
| `ParamGridTestDecoder.java` | Test helper record decoding CSV rows into action/next-state/reward/flags for `TestEnvironmentSplittingPath` |

Note: `TestTabularMemory.java` is a pre-existing misplacement in the Java repo (it belongs to chapter 2, not chapter 3) — flagged as a documentation/organization inconsistency, not something to fix here (Java repo is read-only). When translating chapter 3 tests, this file should be skipped/ignored since its subject matter was already handled during the chapter 2 translation.

## 3. Runnable examples

**`RunnerPolicyEvaluatorSplittingPath`**
* Purpose: build the splitting-path environment, evaluate a chosen fixed policy over `nFits = 1000` sampled transitions with a decaying learning rate, and plot the resulting learned state values as a heat map.
* Parameters: `polChosen` (`OPTIMAL` by default, `RANDOM` alternative — a static field, not a CLI arg), `NOF_FITS = 1_000`.
* Factory/configuration used: `EvaluatorDependenciesFactory.produce(NOF_FITS)`, `StateValueMemoryPlotterFactory.produce(...)`.
* Training/evaluation performed: `PolicyEvaluatorSplittingPath.of(dep).evaluate(policy)` — policy evaluation, not policy improvement/control.
* Outputs: fitted `StateValueMemoryGrid` (in-memory), a saved PNG heat-map chart at `pathpic.ch3` (from `relexp.properties`) named `"splitting_path_values" + policyName`, plus an interactive Swing chart window (`SwingWrapper.displayChart()` — not relevant for a Python translation, matplotlib's `plt.show()` covers the equivalent role).
* Plots produced: one heat map of learned state values over the grid.

**`RunnerLogarithmicDecay`**
* Purpose: visualize the shape of the logarithmic learning-rate decay schedule used by the evaluator, independent of any environment.
* Parameters: `OUT_END = 0.01`, `ITERATION_END = 10_001`, three starting values `START_LIST = [90, 50, 10]`.
* Uses `core.foundation.gadget.math.LogarithmicDecay` directly and `core.plotting_core.plotting_2d.ManyLinesChartCreator` (shared plotting layer, not chapter-specific).
* Outputs: saved PNG (`"logarithmic_decay"`) plus an interactive chart window.
* Plots produced: one line chart with 3 series (one per starting value), x-axis = iteration (0..10000), y-axis = "Learning rate (%)".
* Useful to read before `RunnerPolicyEvaluatorSplittingPath` to understand the decay behavior in isolation.

## 4. Required core dependencies

From `core.gridrl` (grid-world shared foundation, also used by chapters 4-7):
* `StateGrid` — immutable (x, y) state wrapper with `ofApplyingAction(ActionGrid)` and `clip(min, max)`.
* `ActionGrid` — enum {N, E, S, W} with per-action (deltaX, deltaY, arrow-symbol) and a static `random()` helper (unused by ch3 itself, but part of the enum).
* `StepReturnGrid` — step-result value object (`sNext`, `reward`, `isFail`, `isTerminal`).
* `EnvironmentGridI` — interface: `name()`, `step(state, action)`, `informer()`.
* `InformerGridParamsI` — interface with default methods (`isTerminal`, `validateStateAndAction`, `validateTerminalState`) plus abstract queries (bounds, valid actions/states, wall/terminal/fail checks, reward lookups, xy min/max).
* `StartStateSupplierGridI` — interface: `environmentName()`, `getStartState()`.
* `StateValueMemoryGrid` — tabular `dict`-backed state->value memory with `read`, `write`, `fit(s, target, lr) -> error` (TD-style: `err = target - old; write(old + lr*err)`), `createZeroDefault()`/`of(default)`.

**None of `core.gridrl` exists yet in the Python repo** (`C:/PythonCode/relexp-python/src/core` currently only has `gadget/math/bucket_finder.py`, `gadget/training/train_data.py`, `util/math_util.py` from chapter 2). This entire package must be translated from scratch for chapter 3, and it will also be needed by chapters 4-7 later, so it belongs in `src/core` (e.g. a new `src/core/gridrl/` module), not duplicated per chapter.

From `core.foundation.gadget.math`:
* `LogarithmicDecay` — **missing in Python**, must be translated. Formula: fit `out(t) = exp(C) * exp(-gamma*t)` from `(outStart, outEnd, timeEnd)` via `C = ln(outStart)`, `gamma = -ln(max(1e-20, outEnd)/outStart)/timeEnd`; `calcOut(time)` validates `0 <= time <= timeEnd`. Reused by chapters 5, 6, 8, 10, 12 — belongs in shared core (e.g. `src/core/gadget/math/logarithmic_decay.py`), not chapter-local.

From `core.foundation.util.math.MathUtil`:
* `clip(double, double, double)` — **already translated** as `clip(value, min_value, max_value)` in `C:/PythonCode/relexp-python/src/core/util/math_util.py`. Reuse it directly for `StateGrid.clip`; no new translation needed for this piece.
* `getRoundedNumberAsString` (used by the chapter's plotter for heat-map cell text) has a Java duplicate in `core.foundation.util.formatting.NumberFormatterUtil` too — trivial (`f"{value:.{n}f}"` equivalent), does not warrant a dedicated core module; can be inlined in the plotting code.

From `core.foundation.util.rand.RandUtil` and `core.foundation.gadget.set.SetUtils`:
* Used for: uniform double in `[0,1)` (policy's coin flip at the split state) and picking a uniformly random element from a `Set<StateGrid>` (random start-state supplier). Both are thin wrappers around `Math.random()` / random list indexing. **Not present in Python core and arguably not needed as dedicated modules** — idiomatic Python (`random.random()`, `random.choice(list(...))`) covers this directly; a translator should judge whether a shared `core` random-utils module is worth it or whether inlining stdlib `random` calls in the chapter-3 policy/supplier code is preferable given the project's "avoid unnecessary boilerplate" guidance. If a later chapter needs more of `RandUtil`'s surface (e.g. `randomIndices`), a shared module may become worthwhile then.

From `core.foundation.gadget.pos.PosXyInt` — a trivial (x, y) record used only as `xyMin()/xyMax()` bounds for `StateGrid.clip`. Likely fine to fold into whatever Python `gridrl` module represents grid coordinates (e.g. reuse the state/coordinate type or a small `NamedTuple`) rather than a separate class.

**Plotting-related core** (`core.foundation.config.ConfigFactory`/`PathAndFile`/`PlotConfig`, `core.plotting_core.chart_saving_and_plotting.ChartSaver`, `core.plotting_core.plotting_2d.ManyLinesChartCreator`, `core.plotting_rl.chart.StringTextChartFactory`): all **missing in Python** and chapter-3-relevant only for the two runners' plotting steps. Per CLAUDE.md project conventions, these should be translated as Matplotlib-based plotting functions that preserve *what* is plotted (semantic meaning), not the XChart/JFreeChart API surface — see section 8 below. `ConfigFactory`'s role (resolving output picture paths per chapter, e.g. `pathpic.ch3`) can likely be replaced by a simple `pathlib`-based convention (e.g. writing under a `run/ch3` output folder) rather than a literal properties-file translation; note in `HOW_TO_USE.md` that Java uses `src/main/resources/relexp.properties` keys `pathpic.ch2`...`pathpic.ch14`.

Nothing in `core.nextlevelrl` or `core.learninggadgets`/`core.learningutils` is used by chapter 3.

## 5. Architecture / dependency flow

```
run (RunnerPolicyEvaluatorSplittingPath, src/run/java/ch3)
  -> factory (chapters.ch3.factory: EnvironmentParametersSplittingFactory, EvaluatorDependenciesFactory)
    -> implem (chapters.ch3.implem.splitting_path_problem: EnvironmentSplittingPath, InformerSplitting,
                EvaluatorDependencies, PolicyEvaluatorSplittingPath)
      -> chapters.ch3.policies (SplittingPathPolicyOptimal / SplittingPathPolicyRandom)
      -> core.gridrl (StateGrid, ActionGrid, StepReturnGrid, StateValueMemoryGrid, informer/env/start-state interfaces)
      -> core.foundation.gadget.math.LogarithmicDecay
    -> plotting (chapters.ch3.plotting.StateValueMemoryPlotter, factory.StateValueMemoryPlotterFactory)
      -> core.plotting_rl.chart.StringTextChartFactory, core.plotting_core.chart_saving_and_plotting.ChartSaver

run (RunnerLogarithmicDecay, src/run/java/ch3)  -- standalone, no environment
  -> core.foundation.gadget.math.LogarithmicDecay
  -> core.plotting_core.plotting_2d.ManyLinesChartCreator
```

Chapter 3's own environment (`EnvironmentSplittingPath` and related factory classes) is later **reused by chapters 5 and 6** (Monte Carlo / multi-step agents), so its Python translation should be written as clean, reusable chapter-3 code — not something a later-chapter translator will need to duplicate.

## 6. Behavior that must be preserved

**Grid layout** (from `EnvironmentParametersSplittingFactory`): 6 columns x 3 rows (`x` in [0,5], `y` in [0,2]). Valid actions restricted to `{N, E, S}` (no West — commented out in Java). Walls form a corridor: all of row `y=2` for `x` in [0,1], all of row `y=1` for `x` in [3,5], all of row `y=0` for `x` in [0,1]. Split state: `(2,1)`. Goal (terminal, non-fail) states: `(5,2)` and `(5,0)`. No fail states (`getFailStates()` returns an empty set). Reward at goal: `1.0` at `(5,2)`, `0.0` at `(5,0)`; move reward `0.0` everywhere else.

**Step logic** (`EnvironmentSplittingPath.step`): validate `(state, action)`; compute a candidate next state by applying the action's delta then clipping to grid bounds; if that candidate is a wall, stay in place (`s` unchanged) instead; determine `isFail`/`isTerminal` from the *resulting* state; reward = `(isTerminal ? rewardAtTerminalPos(sNext) : 0) + rewardMove` — i.e. terminal reward and move reward are additive, not either/or (move reward happens to be 0 in this chapter's config, but the formula matters for later reuse).

**Policies**: `SplittingPathPolicyOptimal` — East everywhere except North at the split state (deterministic, leads to the `(5,2)` reward-1 goal). `SplittingPathPolicyRandom` — East everywhere except at the split state, where it is North or South with equal probability (0.5 threshold on a uniform draw in `[0,1)`).

**Start-state sampling**: `StartStateSupplierGridRandomSplitting.getStartState()` picks uniformly at random from **all** valid non-wall states, i.e. `statesExceptSplit` union the split state itself (via `InformerSplitting.getAllStates()`), rebuilding the parameters/informer *on every call* (mirrors Java exactly, even though it's a bit wasteful — worth preserving the "recompute" behavior or documenting a deliberate optimization if simplified). The alternative fixed-start supplier (`StartStateSupplierGridMostLeftSplitting`, state `(0,1)`) exists but is **not wired into the runner** — a code comment explicitly warns it "will not work, only fitted from start state" (i.e. single-fixed-start-state training under-samples the state space so most of `V` never gets fitted). Preserve this as a documented alternative, not the active path.

**Evaluation loop** (`PolicyEvaluatorSplittingPath.evaluate`), the core update-ordering to preserve exactly:
1. clear `errorList`
2. for `i` in `0..nFits-1`:
   a. sample start `state` (fresh call each iteration — no episode concept, single-step sampling)
   b. `action = policy.chooseAction(state)`
   c. `sr = environment.step(state, action)` -> `(stateNext, reward, isFail, isTerminal)`
   d. `valueNext = memory.read(stateNext)` (bootstrapped estimate of next state, **even if terminal** — no special-casing of terminal states to zero; this matters because `StateValueMemoryGrid` has no entry for `sNext` unless previously written, so it defaults to `0.0`... but nothing zeroes it explicitly on terminal, that's incidental to defaults, not enforced)
   e. `valueTar = discountFactor * valueNext + reward`
   f. `lr = learningRate.calcOut(i)` — learning rate is a function of the *iteration index*, not visit count per state
   g. `memory.fit(state, valueTar, lr)` — TD-style update: `err = valueTar - V(state); V(state) += lr * err`
   h. append `abs(valueTar - memory.read(state))` to `errorList` (note: this reads `memory.read(state)` *after* the fit, so it's the post-update residual, not the pre-update TD error — subtle but should be preserved exactly since it's a diagnostic, not part of the learning rule)

**Learning rate / discount factor**: `LEARNING_RATE = (0.01, 0.01)` (start == end, so effectively **constant** `lr = 0.01` throughout despite being wrapped in a `LogarithmicDecay` — worth flagging since `RunnerLogarithmicDecay`'s example uses much larger, actually-decaying starts of 90/50/10). `DISCOUNT_FACTOR = 1.0` (undiscounted).

**Randomness**: two independent sources of stochasticity — (1) `StartStateSupplierGridRandomSplitting` picks a uniformly random valid state each fit; (2) `SplittingPathPolicyRandom` (only used if `polChosen = RANDOM`) makes a 50/50 North/South choice at the split state. Both use Java's `Math.random()` (no explicit seed anywhere in ch3 code) — Python translation should likewise use an unseeded (or test-seeded) RNG; tests should not assume determinism for these paths (Java's own tests handle this by checking *set membership* of possible outcomes rather than exact values — see `TestSplittingPathPolicyRandom` and `TestEnvironmentSplittingPath`'s design, which sidesteps randomness by testing `step()` with an explicit action rather than through the policy).

**No episode/reset logic**: unlike typical trainers, this evaluator has no episode boundaries — each of the `nFits` iterations independently samples a fresh start state and does exactly one step. There is no multi-step trajectory, no explicit terminal-triggered reset.

## 7. Existing Java tests

* `TestEnvironmentSplittingPath` — parameterized (`@CsvSource`) tests of `step()` from states `(0,1)`, `(2,1)` [split], `(4,2)`, `(4,0)`, covering each action's `(sNext, reward, isFail, isTerminal)`. Confirms wall-blocking (e.g. `S` from `(0,1)` stays at `(0,1)` because `(0,0)` is a wall), and that stepping `E` from `(4,2)`/`(4,0)` reaches the two differently-rewarded goals (`reward=1` vs `reward=0`).
* `TestSplittingPathPolicyOptimal` — confirms East is chosen (and results in `x+1`) from any non-split state, and North is chosen at the split state (`(2,1) -> (2,2)`).
* `TestSplittingPathPolicyRandom` — confirms East from non-split states, and confirms the split-state result is one of `{(2,2), (2,0)}` (set-membership check, not exact — accounts for randomness).
* `TestStateValueMemoryGrid` — CORE-level tests (not chapter-3-specific) of `StateValueMemoryGrid`: empty on construction, default-value read, write-then-read, and `fit` increasing value toward a higher target with positive error. Should be translated as a **core** test, not duplicated as a chapter-3 test.
* `TestTabularMemory` — misplaced; actually chapter-2 material (`chapters.ch2.domain.fitting.TabularMemory`). Not applicable to chapter 3 translation; already covered by the chapter 2 Python translation's own tests.
* `ParamGridTestDecoder` — test-only helper record for decoding CSV rows; translate as a small test helper/fixture (e.g. a dataclass or plain tuple unpack) if useful, not production code.

## 8. Plotting behavior

**Heat map (`StateValueMemoryPlotter`, used by `RunnerPolicyEvaluatorSplittingPath`)**:
* Data: a `nRows x nCols` grid (rows = y from 0 to `posYMinMax.max`, cols = x from 0 to `posXMinMax.max`) of *strings* — `"."` for wall or terminal cells, otherwise the fitted state value rounded to 2 decimal digits.
* This is a **text-annotated heat map**, not a numeric-colormap-only plot: every non-wall/non-terminal cell shows its rounded `V(s)` as text; walls and terminal states are marked `.`.
* No explicit numeric axis labels beyond grid row/column position; the "meaning" is spatial (each cell = one grid state) with the fitted value overlaid as text, letting the reader visually trace the path from the split point toward the two differently-valued goal branches.
* Saved as PNG (`splitting_path_values<PolicyName>.png`) to the chapter's configured output path, and also shown interactively (Swing in Java; `plt.show()` is the Python analog for an interactive runner).
* Depends on shared plotting infra (`core.plotting_rl.chart.StringTextChartFactory`, `core.plotting_core.chart_saving_and_plotting.ChartSaver`, `core.foundation.config.PlotConfig`/`PathAndFile`) — none of which exist in Python yet; translate as Matplotlib equivalent (e.g. `imshow`/`pcolormesh` with per-cell text annotations, or `seaborn.heatmap(annot=True)`-style — CLAUDE.md prefers plain Matplotlib/NumPy over adding new third-party deps unless already used elsewhere in the Python repo).

**Line chart (`RunnerLogarithmicDecay`, via `ManyLinesChartCreator`)**:
* x-axis: iteration, 0 to 10000 (label "Iteration", tick spacing 5000).
* y-axis: "Learning rate (%)".
* 3 series, one per starting value `{90, 50, 10}`, each decaying logarithmically to `0.01` over 10001 iterations; series legend label = the starting value as a string (e.g. `"90"`, `"50"`, `"10"`).
* Purely illustrative of the decay shape — no environment/agent involved; a good target for a small, easily-testable Python plotting function (`plot_logarithmic_decay(starts, out_end, iteration_end) -> Axes`) per CLAUDE.md's guidance to return figure/axes objects for testability.

## 9. Suggested Python files

Following the ch2 style (snake_case modules, small focused files, dataclasses/records where useful) and the project's `src/chapters/chN`, `src/core`, `run/chN`, `tests/chapters/chN` layout:

Core (new, shared, to be reused by chapters 4-7 for `gridrl`, and 5/6/8/10/12 for `LogarithmicDecay`):
* `src/core/gridrl/state_grid.py` — `StateGrid` (frozen dataclass or `NamedTuple`, `x`, `y`), `apply_action`, `clip`.
* `src/core/gridrl/action_grid.py` — `ActionGrid` (Python `Enum` with `delta_x`, `delta_y`, arrow symbol).
* `src/core/gridrl/step_return_grid.py` — `StepReturnGrid` dataclass (`s_next`, `reward`, `is_fail`, `is_terminal`).
* `src/core/gridrl/informer_grid_params.py` — `InformerGridParamsI` (likely a `Protocol` or ABC with the default `is_terminal`/validation methods as free functions or mixin).
* `src/core/gridrl/environment_grid.py` — `EnvironmentGridI` protocol/ABC (`name`, `step`, `informer`).
* `src/core/gridrl/start_state_supplier_grid.py` — `StartStateSupplierGridI` protocol/ABC.
* `src/core/gridrl/state_value_memory_grid.py` — `StateValueMemoryGrid` (dict-backed, `read`/`write`/`fit`).
* `src/core/gadget/math/logarithmic_decay.py` — `LogarithmicDecay` dataclass/class with `calc_out(time)`.
  (Reuse existing `src/core/util/math_util.py::clip` for `StateGrid.clip` — no new clip translation needed.)

Chapter 3 (`src/chapters/ch3`):
* `src/chapters/ch3/implem/environment_parameters_splitting.py` — `EnvironmentParametersSplitting` dataclass.
* `src/chapters/ch3/implem/informer_splitting.py` — `InformerSplitting`.
* `src/chapters/ch3/implem/environment_splitting_path.py` — `EnvironmentSplittingPath`.
* `src/chapters/ch3/implem/start_state_suppliers.py` — both `StartStateSupplierGridRandomSplitting` and `StartStateSupplierGridMostLeftSplitting` (small enough to share a module; keep the "not wired in / documented limitation" comment).
* `src/chapters/ch3/implem/evaluator_dependencies.py` — `EvaluatorDependencies` dataclass.
* `src/chapters/ch3/implem/policy_evaluator_splitting_path.py` — `PolicyEvaluatorSplittingPath.evaluate(...)`.
* `src/chapters/ch3/policies/splitting_path_policy.py` — policy protocol + `SplittingPathPolicyOptimal`, `SplittingPathPolicyRandom` (small enough to share a module, or split as ch2 does).
* `src/chapters/ch3/factory/environment_parameters_splitting_factory.py`
* `src/chapters/ch3/factory/evaluator_dependencies_factory.py`
* `src/chapters/ch3/factory/state_value_memory_plotter_factory.py`
* `src/chapters/ch3/plotting/state_value_memory_plotter.py` — function(s) returning a Matplotlib `Figure`/`Axes` for the annotated heat map.

Runners (`run/ch3`):
* `run/ch3/runner_policy_evaluator_splitting_path.py`
* `run/ch3/runner_logarithmic_decay.py`

Tests (`tests/chapters/ch3`, plus `tests/core`):
* `tests/core/gridrl/test_state_value_memory_grid.py` (core-level, mirrors `TestStateValueMemoryGrid`)
* `tests/core/gadget/math/test_logarithmic_decay.py` (new; no direct Java test exists but behavior is simple/critical enough to warrant one per CLAUDE.md's "add small behavioral tests when useful")
* `tests/chapters/ch3/test_environment_splitting_path.py` (mirrors `TestEnvironmentSplittingPath`)
* `tests/chapters/ch3/test_splitting_path_policy_optimal.py`
* `tests/chapters/ch3/test_splitting_path_policy_random.py`
* (skip translating `TestTabularMemory.java` — it's chapter-2 material misplaced in the Java ch3 test package)

## 10. Risks and ambiguities

* **`core.gridrl` is a large, brand-new core surface for this chapter.** Chapter 3 only exercises a subset of `InformerGridParamsI`/`EnvironmentGridI` (no agent, no trainer, no `StateActionGrid`/`ActionSelectorGrid`/`TrainerGridI` etc. from the same package — those are used by later chapters like ch4). The translator should implement only what chapter 3 needs now (`StateGrid`, `ActionGrid`, `StepReturnGrid`, `EnvironmentGridI`, `InformerGridParamsI`, `StartStateSupplierGridI`, `StateValueMemoryGrid`) and extend `core/gridrl` incrementally as later chapters require more, per CLAUDE.md's "do not translate unrelated core code" instruction — but should design the module boundary sensibly since chapters 4-7 will add to it.
* **Effectively-constant learning rate is easy to mistranslate as a bug.** `EvaluatorDependenciesFactory`'s `LEARNING_RATE = (0.01, 0.01)` makes `LogarithmicDecay` degenerate to a constant 0.01 for the main runner, even though the class supports real decay (as shown by `RunnerLogarithmicDecay`'s 90/50/10 examples). Preserve this exactly — do not "fix" it to look more like a decaying schedule.
* **Diagnostic error uses post-update value, not pre-update TD error.** `errorList.add(Math.abs(valueTar - memory.read(state)))` is computed *after* `memory.fit(...)` already wrote the new value, so it's `|target - new_value|`, not the actual TD error `|target - old_value|` used inside `fit`. This is a minor Java quirk (or arguably an off-by-one intent) that should be preserved as-is unless the reader wants to fix it — flagging it here as an ambiguity rather than "fixing" it silently, since CLAUDE.md says to preserve observable behavior.
* **Start-state supplier recomputes parameters/informer on every call.** `StartStateSupplierGridRandomSplitting.getStartState()` calls `EnvironmentParametersSplittingFactory.produce()` and rebuilds `InformerSplitting` fresh every single fit iteration (1000x for the default runner) rather than caching them once. This is presumably just Java implementation laziness, not a meaningful behavior to preserve exactly, but a literal translation would carry the same inefficiency — a Python translator may reasonably simplify this (construct once, reuse) since it doesn't change observable RL behavior, but should note the deviation.
* **`StartStateSupplierGridMostLeftSplitting` is dead code from the runner's perspective** (never selected) but is part of the chapter's public API/tests-adjacent surface. Translate it (it's simple) but keep it clearly marked as not wired into the default runner, matching the Java comment.
* **Randomness/determinism**: no RNG seeding anywhere in ch3 Java code. Python tests for `SplittingPathPolicyRandom` and the random start-state supplier must use set-membership/statistical assertions (as Java does) rather than exact-value assertions, or inject a seedable RNG if the translator wants deterministic tests — either is consistent with the Java reference, but exact-value assertions without seeding would be flaky and should be avoided.
* **Interface vs. Protocol design choice**: Java's `InformerGridParamsI`/`EnvironmentGridI`/`StartStateSupplierGridI`/`SplittingPathPolicyI` are plain interfaces (one with default methods). Idiomatic Python could use `typing.Protocol`, ABCs, or simply duck-typing with no formal interface at all (functions/dataclasses), consistent with CLAUDE.md's "avoid unnecessary Java-style boilerplate such as ... interfaces that provide no value in Python." The analysis leaves this choice to the chapter-converter step but flags it as a design decision, not a translation detail to get "right" or "wrong."
* **Plotting infra gap is the largest missing piece.** None of `ConfigFactory`, `PathAndFile`, `PlotConfig`, `ChartSaver`, `ManyLinesChartCreator`, `StringTextChartFactory` exist in Python. Chapter 2's plotting modules (`src/chapters/ch2/plotting/*.py`) should be checked for an established pattern (e.g. functions returning `Axes`, no config-file-driven path resolution) before inventing a new one for chapter 3 — consistency with the ch2 precedent matters more than mirroring Java's config-file-based path resolution.
