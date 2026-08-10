# Chapter 5 Conversion Notes (core-converter)

## Core files translated

* `src/core/gadget/math/moving_average.py` (new) — `MovingAverage`, a
  fixed-length sliding-window average. Translated directly from
  `C:/JavaCode/relexp-java/src/main/java/core/foundation/gadget/math/MovingAverage.java`.
  Constructor `MovingAverage(length_window, in_list)`; methods
  `add_value(value) -> float`, `average() -> float`, `filled() -> bool`,
  `get_filtered() -> list[float]`. Placed as a sibling of
  `logarithmic_decay.py` in `src/core/gadget/math/`, matching the
  analysis's recommendation and mirroring that file's `@dataclass` +
  `__post_init__` style for derived/mutable state.

  Behavior preserved exactly: `average()` of an empty window is `0.0`
  (not a `ZeroDivisionError`); the window grows until it reaches
  `length_window`, then each further `add_value` evicts the oldest
  element before appending the new one (`filled()` checked *before* the
  push, same order as Java's `if (filled()) deque.removeFirst(); deque.addLast(value);`);
  `get_filtered()` maps every input element through `add_value` in
  order, producing one output per input (a running window average, not
  a decimation/truncation).

## Existing core functionality reused (no changes)

Re-checked ch5-analysis.md's "already translated" list against
`src/core` — all present, none needed changes:

* `src/core/gadget/math/logarithmic_decay.py` — `LogarithmicDecay`.
* `src/core/gadget/cond/counter.py` — `Counter`.
* `src/core/gadget/normal_distribution/normal_sampler.py` — `NormalSampler`.
* `src/core/gridrl/*` — `state_grid.py`, `action_grid.py`,
  `step_return_grid.py`, `informer_grid_params.py`,
  `state_value_memory_grid.py`, plus the rest of the gridrl package
  (already used by chapter 3/4 code chapter 5's `splitting` implem
  reuses).

No other core gaps found; `MovingAverage` was the only missing shared
piece for chapter 5, confirming the analysis.

## Python-specific decisions

* Used `collections.deque` (no `maxlen`, manual `popleft()`/`append()`)
  rather than a `maxlen`-bounded deque, to keep the eviction-order logic
  a literal, obviously-correct mirror of the Java `filled()` -> `removeFirst()`
  -> `addLast()` sequence rather than relying on `deque(maxlen=...)`'s
  implicit auto-eviction (behaviorally equivalent, but less directly
  comparable to the Java source per CLAUDE.md's "easy to compare" goal).
* `_deque` is a `field(init=False, repr=False)` initialized in
  `__post_init__`, matching `LogarithmicDecay`'s pattern for
  constructor-derived mutable/computed state.
* Not frozen (unlike `MeanAndStd`/`BucketFinder`) since `MovingAverage`
  is inherently stateful/mutable (`add_value` mutates the window) —
  matches the Java class's mutable-object shape.

## Unresolved dependencies

None. Nothing else from ch5-analysis.md's "Missing" section (section 4)
remains — the MC domain framework itself (`EnvironmentMcI`, `PolicyMcI`,
`EpisodeGenerator`, evaluators, etc.) is chapter-owned per the analysis
and belongs in `src/chapters/ch5/domain`, not `src/core`; that is
`chapter-converter`'s scope, not core-converter's.

## Test result

`python -m pytest tests/core/gadget/math/test_moving_average.py -v` —
10/10 passed, no test modifications made.

`python -m pytest tests/core -q` — 180/180 passed (170 pre-existing +
10 new), confirming no regression to existing core tests.

---

# Chapter 5 conversion notes (chapter-converter)

## Chapter files translated

Domain (`src/chapters/ch5/domain/`, chapter-owned per CLAUDE.md, not
`core`):
* `environment/environment_mc.py` — `StepReturnMc`, `ExperienceMc`
  (frozen dataclasses + `.of(...)`). `StateMcI`/`ActionMcI`/`ParametersMcI`/
  `StartStateSupplierI`/`PolicyMcI`/`StateMemoryMcI`/`StateActionMemoryMcI`
  marker interfaces were **not** translated as `Protocol`s — nothing in
  the test suite imports them, states/actions are duck-typed with their
  own value equality, and every domain-level test already passes plain
  fakes (strings, small classes) without needing a shared type. Adding
  them would be pure ceremony per CLAUDE.md's "avoid unnecessary
  interfaces" guidance.
* `episode_generator/episode_generator.py` — `EpisodeGenerator`, no step
  cap (matches Java; safe for all three concrete environments).
* `policy_evaluator/evaluator_settings.py`, `evaluator_dependencies.py`,
  `experiences_info.py` (`is_first_visit`), `state_policy_evaluation_mc.py`,
  `state_action_policy_evaluation_mc.py` — the shared first-visit MC
  update algorithm, translated literally including the PRE-update error
  convention (target minus the value read before the write) that the
  test-writer's docstrings flag as genuinely different from chapter 3's
  POST-update residual convention — not unified, per the test spec.

Implem:
* `implem/walk/` — `action_walk.py`, `state_walk.py`,
  `random_walk_parameters.py`, `environment_walk.py`, `memory_walk.py`,
  `policy_mc_walk.py`, `start_state_supplier_walk.py`. Preserves the
  `[2,4)` exclusive-upper-bound start-state quirk (`random.randrange`,
  not `random.randint`) and the walk's zero/-1/+1 reward shape exactly.
* `implem/dice/` — `action_dice.py`, `state_dice.py`, `dice_parameters.py`,
  `environment_dice.py`, `state_action_memory_dice.py`, `policy_dice.py`,
  `start_state_supplier_dice.py`. No separate `StateActionDice` wrapper
  class or `converter/state_type_converter.py` module — Python's dict
  keys use plain `(state, action)` tuples directly (both are already
  hashable frozen dataclasses/enums), and read/write signatures take
  `(state, action)` explicitly, so Java's runtime-type-safety downcast
  helper has no Python equivalent need. `StateMemoryDice` (the
  Java-only plotting-projection helper) was also not translated as a
  separate class — `plotting/heat_map_dice.py` reads directly from
  `StateActionMemoryDice`, matching the test-writer's documented
  judgment call (ch5-test-notes.md item 5).
* `implem/splitting/` — `state_splitting_mc.py`, `action_splitting_mc.py`,
  `splitting_path_adapter.py`, `environment_splitting_mc.py`,
  `policy_mc_splitting_optimal.py`, `policy_mc_splitting_random.py`,
  `start_state_supplier_most_left_splitting.py`,
  `start_state_supplier_random_splitting.py`, `state_memory_splitting.py`.
  Pure adapter over chapter 3's already-translated
  `EnvironmentSplittingPath`/policies — no grid logic duplicated.
  `ActionSplittingMc` was given ordinary value equality (a deliberate,
  documented deviation from Java's identity-equality gap — see
  ch5-test-notes.md item 4). The `EnvironmentSplittingMc.name()` ==
  `"splitting"` vs. `EnvironmentSplittingMc.NAME` == `"Splitting"`
  case-mismatch bug is preserved exactly, not unified.

Factory (`src/chapters/ch5/factory/`):
* `grid_parameters_walk_factory.py` — uses the semantically-intended
  `x_min=1` rather than Java's `.xMax(1).xMax(5)` typo (verified
  behaviorally identical for the walk's actually-reachable states;
  reported, not silently reproduced).
* `walk_dependencies_factory.py`, `dice_dependencies_factory.py` — both
  `produce()` functions gained an optional `n_iterations` override
  (Java hardcodes this via a static constant/settings object) so
  runners/tests can use a small workload without touching production
  defaults; the default value matches Java's book-scale constant exactly.
* `splitting_dependencies_factory.py` — `produce_optimal_policy(settings)`
  / `produce_random_policy(settings)`, renamed from Java's
  `optimalPolicy`/`createSplittingRandomPolicy` for consistency with
  every other factory's `produce...` naming in this codebase (per
  ch5-test-notes.md's documented judgment call).
* `HeatMapWithTextFactoryWalk`/`Dice`/`GridProperties` were **not**
  translated as separate factory classes — their layout logic was
  folded directly into the plotting modules below (Java-plotting-API
  ceremony, not meaningful data, per CLAUDE.md's plotting guidance).

Plotting (`src/chapters/ch5/plotting/`):
* `heat_map_walk.py` — `get_value_row`/`plot_walk_values`: a
  straightforward single-row layout reproducing the *visual meaning* of
  Java's `x+(y-1)*100`-indexed 3-row heat map (one real row of values,
  framed) without the indexing trick itself.
* `heat_map_dice.py` — `get_value_grid`/`plot_dice_values`: count x sum
  grid per action, "." for `StateDice.is_valid()`-false cells.
* `error_vs_iteration_plotter.py` — `plot_error_vs_iteration` (single
  line, x-label "Fit", used by the dice runner) and
  `plot_mc_vs_td_error` (two lines labeled "Monte carlo"/"Policy
  evaluation", x-label "Iteration", used by the splitting comparison
  runner) — both `MovingAverage`-smoothed, matching Java's exact label
  strings (deliberately different per-runner, not unified).

## Runners translated (`run/ch5/`)

* `runner_policy_evaluation_walk.py` — `main(n_iterations=10_000,
  show=True) -> (dependencies, ax)`.
* `runner_policy_evaluation_dice.py` — `main(n_iterations=10_000,
  show=True) -> (dependencies, [ax_t, ax_s, ax_error])`. Java's runner
  saves both heat maps to chapter 9's picture folder
  (`ConfigFactory.pathPicsConfig().ch9()`), an evident copy-paste bug;
  since this Python codebase has no per-chapter save-path config at all
  (ch3/ch4 precedent — runners just return `Axes`), there was nothing to
  either propagate or "fix" — the runner simply returns the axes titled
  under chapter 5's own naming (`"DiceT"`, `"DiceS"`), which is the
  sensible chapter-5-appropriate behavior called for in this agent's
  brief.
* `runner_plot_error_versus_iteration_for_splitting_path.py` —
  `main(n_iterations_mc=20_000, n_fits_td=10_000, show=True) ->
  (dependencies_mc, dependencies_td, ax)`. Reuses chapter 3's
  `evaluator_dependencies_factory.produce(n_fits)` directly for the TD
  side (its default `StartStateSupplierGridRandomSplitting` and
  `LEARNING_RATE_START=LEARNING_RATE_END=0.01`/`DISCOUNT_FACTOR=1.0`
  already match what Java's runner wires up explicitly). The MC side's
  start-state supplier is overridden after construction via a plain
  field reassignment (`dependencies.start_state_supplier = ...`),
  mirroring Java's `.withStartStateSupplier(...)` wither — `EvaluatorDependencies`
  is a mutable dataclass, so this is the simplest equivalent (per
  ch5-analysis.md section 6's suggestion). Both error lists are
  safely sliced (`[:min(N_FITS_MAX_PLOTTING, len(...))]`) rather than
  hard-indexed, avoiding a possible `IndexError` if a future parameter
  choice produced fewer than 10,000 entries.

Verified all three runners also run at full Java book-scale
(10,000 / 10,000 / 20,000+10,000 iterations) in about 1.5s total,
producing 15,023 dice error entries and 59,922 MC / 10,000 TD splitting
error entries — comfortably clearing the "at least 10,000 entries"
assumption flagged in ch5-analysis.md section 3/10.

## Python-specific decisions

* `EvaluatorDependencies` (ch5) is a plain mutable `@dataclass`, matching
  ch3's `EvaluatorDependencies` pattern — `error_list`/memory mutation
  and the splitting-comparison runner's start-state-supplier override
  both rely on in-place mutability.
* `EnvironmentSplittingMc.NAME` is a `ClassVar[str]` so it behaves as a
  true class-level constant (mirroring Java's `public static String
  NAME`) without dataclass treating it as an instance field.
* No `StateTypeConverter` module — Python doesn't need a runtime
  downcast helper the way Java's type-erased generics do; each memory
  class's `read`/`write` simply trusts its caller (matching this
  codebase's existing chapter 3/4 memory classes, none of which
  re-validate argument types either).

## Test result

`python -m pytest tests/chapters/ch5/ tests/core/gadget/math/test_moving_average.py -q`
— **166 passed**, 0 failed, on the first run (no fixer-loop iterations
needed).

`python -m pytest tests/ -q` (full repository suite) — **612 passed**,
0 failed — no regressions to chapters 2/3/4 or core.

## Unresolved problems

None outstanding for chapter 5's production code or tests. Two Java
inconsistencies were identified during translation and are preserved
(not silently fixed), per CLAUDE.md's "report the inconsistency"
guidance:
* `EnvironmentSplittingMc.name()` ("splitting") vs. `.NAME`
  ("Splitting") case mismatch — inert in both Java and Python since
  nothing cross-checks the two strings.
* `RunnerPolicyEvaluationDice`'s Java heat-map save path pointing at
  chapter 9's picture folder — not applicable to the Python port (no
  per-chapter save-path config exists), so the Python runner simply uses
  chapter-5-appropriate titles/return values instead.
