# Chapter 3 Core Conversion Notes (core-converter)

Scope: shared `core` functionality required by chapter 3
(`core.gridrl`, `core.foundation.gadget.math.LogarithmicDecay`, and an
assessment of the plotting-core gap). No chapter-3-specific
(`src/chapters/ch3`, `run/ch3`) production code was written -- that is
the chapter-converter's job.

## New core files created

`src/core/gridrl/` (new package, mirrors Java `core.gridrl`):

* `state_grid.py` -- `StateGrid` frozen dataclass (`x`, `y`), `.of()`,
  `apply_action(action)`, `clip(xy_min, xy_max)`. `clip` reuses
  `src.core.util.math_util.clip` (chapter 2's translation) rather than
  reimplementing clamping, per instructions. Java's trivial `PosXyInt`
  record is not translated -- plain `(int, int)` tuples are used for
  `clip`'s bounds.
* `action_grid.py` -- `ActionGrid` as a Python `Enum` with per-member
  `delta_x`/`delta_y`/`arrow` attributes set via `__init__` (no separate
  `GridActionProperties` wrapper class -- unnecessary in Python).
  `str(action)` returns the arrow (matches Java's `toString()`
  override). `get_all_actions()`, `max_nof_actions()`, `random()`
  (uses stdlib `random.choice`, not a dedicated `RandUtil` translation).
* `step_return_grid.py` -- `StepReturnGrid` frozen dataclass
  (`s_next`, `reward`, `is_fail`, `is_terminal`) with `of` /
  `of_not_terminal` / `of_terminal_fail` factories.
* `informer_grid_params.py` -- `InformerGridParamsI` as an `abc.ABC`
  with abstract query methods plus concrete (non-abstract)
  `is_terminal`, `validate_state_and_action`, `validate_terminal_state`
  default methods, matching Java's interface-with-defaults exactly.
  `Preconditions.checkArgument` failures translated to `ValueError`
  (consistent with the rest of the codebase). An ABC was required
  (not a bare `Protocol`) because the default methods carry real,
  shared logic that structurally-typed `Protocol`s cannot supply.
* `environment_grid.py` -- `EnvironmentGridI` as a `typing.Protocol`
  (`name`, `step`, `informer`) -- no default logic in Java, so no ABC
  needed.
* `start_state_supplier_grid.py` -- `StartStateSupplierGridI` as a
  `typing.Protocol` (`environment_name`, `get_start_state`). Java's
  near-duplicate `StartStateGridSupplierI` (identical signature,
  apparently dead/legacy duplication in the Java repo) was not
  translated -- only `StartStateSupplierGridI` is referenced by
  chapter 3's factories.
* `state_value_memory_grid.py` -- `StateValueMemoryGrid`, dict-backed
  (`dict[StateGrid, float]`), `create_zero_default()` / `of(default)`,
  `size`, `is_empty`, `key_set`, `read`, `write`, `fit`. Confirmed
  directly against the Java source that `fit` returns the **pre-update**
  TD error (`err = valueTar - valOld` computed *before* `write` is
  called) -- exactly what `tests/core/gridrl/test_state_value_memory_grid.py`
  pins down. This is distinct from chapter 3's own evaluator, which
  separately re-reads the memory *after* calling `fit` for its
  diagnostic `error_list` (a chapter-level quirk documented in
  ch3-analysis.md, not something inside this class).

`src/core/gadget/math/logarithmic_decay.py` -- `LogarithmicDecay`
dataclass (`out_start`, `out_end`, `time_end`), `.of()` factory,
`calc_out(time)`. Formula and precondition checks (`time_end > 0`,
`0 <= time <= time_end`, raising `ValueError`) translated exactly from
`core.foundation.gadget.math.LogarithmicDecay`. Verified the
start==end degenerate-constant case used by chapter 3
(`LogarithmicDecay(0.01, 0.01, nFits)`) is preserved as-is, not
"fixed" to look like real decay.

## Existing core functionality reused (not re-translated)

* `src/core/util/math_util.py::clip` -- reused by `StateGrid.clip`.
  No new clip translation added.

## Plotting core -- deliberately NOT translated as a shared `src/core`
## module

`ConfigFactory`, `ChartSaver`, `ManyLinesChartCreator`, and
`StringTextChartFactory` were investigated in
`C:/JavaCode/relexp-java/src/main/java/core/{foundation/config,
plotting_core,plotting_rl}`. Decided **not** to translate these as a
new `src/core/plotting` layer, for three reasons:

1. **No precedent.** Chapter 2 established no shared/core plotting
   module -- its plotting functions (`plot_xy_line`, etc.) live
   entirely under `src/chapters/ch2/plotting/` as small, chapter-local
   Matplotlib functions returning `Axes`. Creating a `src/core`
   plotting layer now would be "a second, inconsistent plotting
   approach," which the task brief explicitly warned against.
2. **The already-written chapter-3 tests don't call for it.**
   `tests/chapters/ch3/test_plotting.py` (written by the test-writer
   step, read directly to confirm) specifies the heat-map plotter
   (`StateValueMemoryPlotter`, `get_string_grid()`/`plot()`) and the
   decay-chart function (`plot_logarithmic_decay(starts, out_end,
   iteration_end, ax=None) -> Axes`) as living entirely under
   `src/chapters/ch3/plotting/` and `src/chapters/ch3/factory/` --
   i.e. plain chapter-local Matplotlib code (`imshow`/text
   annotations for the heat map, `ax.plot` per series for the line
   chart), not a generic shared "chart creator" class. That is
   chapter-converter's file to write, not core-converter's.
3. **`ChartSaver`'s PNG-saving/path-resolution role has no consumer.**
   No existing runner (ch2) saves PNGs to disk, and none of the
   chapter-3 runner-smoke tests
   (`tests/chapters/ch3/test_runner_smoke.py`) check for a saved file
   -- they only check returned `Axes`/`Figure` objects and
   `show=False`. Per CLAUDE.md ("Interactive runners may call
   `plt.show()`"; PNG persistence is not part of the tested contract),
   inventing a `ConfigFactory`/`PathAndFile`/`ChartSaver`-equivalent
   core module would be speculative, untested code -- explicitly
   against "do not translate unrelated core code."

**Flagged for chapter-converter:** build
`src/chapters/ch3/plotting/state_value_memory_plotter.py`
(`StateValueMemoryPlotter` class, `get_string_grid()` returning a
`nRows x nCols` grid of strings -- `"."` for wall/terminal cells,
`f"{value:.2f}"`-style rounded value otherwise -- and `plot(ax=None)`
rendering it as a Matplotlib heat map with one text annotation per
cell) and
`src/chapters/ch3/plotting/logarithmic_decay_plotter.py`
(`plot_logarithmic_decay(starts, out_end, iteration_end, ax=None)`,
one `ax.plot` line per start value, legend label
`str(float(start))` to match Java's `String.valueOf(double)` exactly
-- e.g. `"90.0"`, not `"90"`), following the ch2 precedent of small,
directly-testable functions/classes with no shared "core" plotting
dependency required.

## Unresolved dependencies for later chapters

* `core.gridrl` currently implements only the subset chapter 3 needs
  (`StateGrid`, `ActionGrid`, `StepReturnGrid`, `EnvironmentGridI`,
  `InformerGridParamsI`, `StartStateSupplierGridI`,
  `StateValueMemoryGrid`). Chapters 4-7 will need to extend this
  package with `StateActionGrid`, `ActionSelectorGrid`,
  `StateActionMemoryGrid`, `TrainerGridI`/`TrainerGridDependencies`,
  `AgentGridI`, `EpisodeGridInfo`, `ExperienceGrid`, etc. (all present
  in the Java `core/gridrl` directory but out of scope here) --
  intentionally not translated now per "do not translate unrelated
  core code."
* If a later chapter needs more of Java's `RandUtil` (e.g.
  `randomIndices`), a dedicated `src/core` random-utils module may
  become worthwhile then; chapter 3 only needs `random.random()` /
  `random.choice()` inline, per the test-writer's notes.

## Test run result

```
cd C:/PythonCode/relexp-python && py -m pytest tests/core/gridrl tests/core/gadget/math/test_logarithmic_decay.py -v
```

**48 passed, 0 failed.**

Full `tests/core` suite (including pre-existing chapter-2 core tests,
to confirm no regressions): **67 passed, 0 failed.**

---

# Chapter 3 conversion notes (chapter-converter)

Scope: chapter-3-specific production code (`src/chapters/ch3`,
`run/ch3`), built strictly on top of core-converter's `core.gridrl` /
`LogarithmicDecay` and satisfying the test-writer's tests verbatim (no
test files were modified).

## Chapter files translated (`src/chapters/ch3`)

* `implem/environment_parameters_splitting.py` -- `EnvironmentParametersSplitting`,
  a frozen dataclass mirroring Java's `@Builder @With record` (no
  builder/wither boilerplate needed in Python -- always constructed via
  the factory). `split_state` kept as a `frozenset[StateGrid]` holding
  one element, matching Java's odd `Set<StateGrid> splitState` field
  (structural parity per ch3-test-notes.md ambiguity #5). `reward_move`
  is a plain float field (not a method) -- confirmed against
  `test_environment_parameters_splitting_factory.py::test_move_reward_is_zero`,
  which reads it without parens. `reward_at_fail_pos` is kept even
  though `InformerSplitting.reward_at_terminal_pos` never actually reads
  it (matches the Java record field, which is likewise unused).
* `implem/informer_splitting.py` -- `InformerSplitting(InformerGridParamsI)`,
  implementing all abstract queries plus the two chapter-3-only extras
  (`is_at_split`, `get_all_states`). Inherits `is_terminal`,
  `validate_state_and_action`, `validate_terminal_state` from the core
  ABC's concrete default methods (no reimplementation).
* `implem/environment_splitting_path.py` -- `EnvironmentSplittingPath`
  (`EnvironmentGridI`). `step` preserves the exact Java order: validate,
  compute a candidate next state (`apply_action` then `clip`), fall back
  to the *original* state `s` (not the clipped candidate) if the
  candidate is a wall, derive `is_fail`/`is_terminal` from the resulting
  state, then reward = terminal reward (if terminal) **plus** move
  reward (additive, matching Java's `rTerminal + informer.rewardMove()`
  even though move reward is 0 in this chapter). Exposes `parameters` as
  a plain public attribute (used by the runner to build the policy map,
  standing in for Java's `dependencies.environment().getParameters()`).
* `implem/start_state_suppliers.py` -- both `StartStateSupplierGridMostLeftSplitting`
  (fixed `(0,1)`, documented as NOT wired into the runner, per the Java
  comment "will not work, only fitted from start state") and
  `StartStateSupplierGridRandomSplitting` (the one actually wired in).
  Kept the literal Java behavior of rebuilding
  `EnvironmentParametersSplittingFactory.produce()` +
  `InformerSplitting` fresh on every `get_start_state()` call, rather
  than caching once, since ch3-analysis.md flagged this as an
  intentional-or-not Java inefficiency that doesn't affect observable RL
  behavior either way -- preserved as a literal, easily-comparable
  translation. Uses a local (function-body) import of the factory to
  avoid a module-import cycle (`factory` -> `implem` -> `factory`).
* `implem/evaluator_dependencies.py` -- `EvaluatorDependencies`, a
  **mutable** dataclass (not frozen), since `error_list` and `memory`
  are mutated in place during `evaluate` (`d.errorList().clear()`/`.add(...)`,
  `d.memory().fit(...)` in Java).
* `implem/policy_evaluator_splitting_path.py` -- `PolicyEvaluatorSplittingPath.evaluate`,
  translated as a direct line-for-line port of the Java loop, preserving
  both quirks called out by CLAUDE.md/the test-writer: (1) bootstrapping
  off `memory.read(sr.s_next)` with no special terminal-state zeroing,
  and (2) `error_list.append(abs(value_tar - d.memory.read(state)))`
  computed **after** `memory.fit(...)` already wrote the new value (the
  post-update residual diagnostic quirk) -- not "fixed" to the more
  natural pre-update TD error.
* `policies/splitting_path_policy.py` -- `SplittingPathPolicyI` as a
  `typing.Protocol` (one abstract method, no default logic to share);
  `SplittingPathPolicyOptimal` (East everywhere, North at split) and
  `SplittingPathPolicyRandom` (East everywhere, 50/50 North/South at
  split via unseeded `random.random() > 0.5`, matching Java's unseeded
  `Math.random()`-based coin flip).
* `factory/environment_parameters_splitting_factory.py` -- `produce()`
  builds the exact 6x3 grid (walls, split state, goals/rewards) via
  small private set-builder helpers, mirroring the Java factory's
  `getWallStates`/`getFailStates`/`getGoalStates`/`getStatesMinMaxXatY`
  structure.
* `factory/evaluator_dependencies_factory.py` -- `produce(n_fits)`.
  Preserves the degenerate-constant learning rate
  (`LogarithmicDecay.of(0.01, 0.01, n_fits)`, start == end) and
  `discount_factor = 1.0` exactly, and wires in the random start-state
  supplier (not the fixed one).
* `factory/state_value_memory_plotter_factory.py` -- thin `produce(parameters, memory)`.

## Plotting translated (`src/chapters/ch3/plotting`)

Neither Java plotting class/inline-chart-builder exists in Python's
core, so both were built as small, chapter-local Matplotlib
functions/classes returning `Axes`, following the ch2 precedent
(`src/chapters/ch2/plotting/*.py`) rather than inventing a shared
`src/core` plotting layer (core-converter deliberately left this gap for
chapter-converter to fill; see that section above).

* `state_value_memory_plotter.py` -- `StateValueMemoryPlotter(memory, parameters)`.
  `get_string_grid()` returns a `nRows x nCols` grid of strings (`"."`
  for wall/terminal cells, else the value rounded to 2dp via an f-string
  -- Python's built-in rounding covers Java's
  `NumberFormatterUtil.getRoundedNumberAsString`, no dedicated core
  translation needed for that trivial piece, per ch3-analysis.md
  section 4). `plot(ax=None)` renders the grid as a Matplotlib `imshow`
  heat map (NaN for "." cells, so they render uncolored) with one
  `ax.text` annotation per cell -- verified against
  `test_plotting.py`'s exact text-count and text-content assertions.
* `logarithmic_decay_plotter.py` -- `plot_logarithmic_decay(starts,
  out_end, iteration_end, ax=None)`. One `ax.plot` line per start value,
  x = `range(iteration_end)`, y = `LogarithmicDecay.of(start, out_end,
  iteration_end).calc_out(t)` for each `t` in that range (preserving
  Java's reuse of `ITERATION_END` as both point count and the decay's
  `timeEnd`). Legend label is `str(float(start))` (e.g. `"90.0"`), an
  exact match for Java's `String.valueOf(double)` on unboxed doubles --
  per the test-writer's documented correction of ch3-analysis.md's
  simplified prose example (`"90"` vs. the Java-accurate `"90.0"`).

## Runners translated (`run/ch3`)

Both runners were given a `main(..., show: bool = True)` signature
returning results (not just side effects), per ch3-test-notes.md's
explicit, required deviation from Java's hard-coded static
fields/constants:

* `runner_policy_evaluator_splitting_path.py` -- `main(n_fits=1000,
  policy="OPTIMAL", show=True) -> (EvaluatorDependencies, Axes)`. Builds
  dependencies via the factory, resolves the policy object from a
  `{"OPTIMAL": ..., "RANDOM": ...}` lookup keyed by the `policy` string
  parameter (replacing Java's hard-coded `static Policy polChosen`
  field + `Map<Policy, SplittingPathPolicyI>`), runs
  `PolicyEvaluatorSplittingPath.of(dependencies).evaluate(...)`, then
  plots the fitted memory as a heat map (title includes the policy name,
  echoing Java's `"splitting_path_values" + polChosen.name()` PNG
  filename convention, though no PNG-saving was added -- see
  core-converter's note that no runner/test in this codebase currently
  exercises PNG persistence).
* `runner_logarithmic_decay.py` -- `main(starts=[90.0, 50.0, 10.0],
  out_end=0.01, iteration_end=10001, show=True) -> Axes`. Thin wrapper
  around `plot_logarithmic_decay`.

Both call `plt.show()` only when `show=True`, so tests can run with
`show=False` and inspect the returned `Axes`/dependencies directly.

## Python-specific decisions worth flagging

* **No PNG-saving/`ConfigFactory`-equivalent added.** Matches
  core-converter's explicit decision not to translate
  `ConfigFactory`/`PathAndFile`/`ChartSaver` (no test in this codebase,
  ch2 or ch3, checks for a saved file -- only returned `Axes`/`Figure`
  objects and `show=False`). The runner's heat-map title
  (`"splitting_path_values" + policy`) preserves the *naming intent*
  from Java's PNG filename without adding unused file-I/O.
* **`StartStateSupplierGridRandomSplitting` keeps Java's per-call
  parameter/informer rebuild** rather than caching once at
  construction, as a deliberate literal-translation choice (documented
  above) -- flagged again here in case a later reviewer considers
  caching it; either is behaviorally equivalent and both satisfy
  `tests/chapters/ch3/test_start_state_suppliers.py`.
* **Local import inside `StartStateSupplierGridRandomSplitting.get_start_state`**
  (importing `factory.environment_parameters_splitting_factory` at call
  time, not module load time) avoids a two-way import between
  `chapters.ch3.implem` and `chapters.ch3.factory` -- `factory.*`
  modules import from `implem.*` at module scope, so a module-level
  import in the opposite direction would cycle. This is a Python
  packaging concern with no Java equivalent (Java has no such
  restriction), not a behavior change.
* **Fixed a latent pytest test-collection bug, not chapter-3-specific
  code.** Running `pytest tests` (the whole suite, ch2 + ch3 together)
  failed collection with `import file mismatch` errors on
  `test_plotting.py` and `test_runner_smoke.py`, because neither
  `tests/` nor its subpackages had `__init__.py` files, so pytest's
  rootdir-relative module naming collided between `tests/chapters/ch2/test_plotting.py`
  and `tests/chapters/ch3/test_plotting.py` (same basename, same
  apparent module name, different files). This was latent until chapter
  3 introduced same-named test files alongside chapter 2's (an expected,
  recurring pattern -- chapters 4+ will have `test_plotting.py`/
  `test_runner_smoke.py` too). Fixed by adding empty `__init__.py` files
  to `tests/`, `tests/chapters/`, `tests/chapters/ch2/`,
  `tests/chapters/ch3/`, `tests/core/`, and its subpackages
  (`gadget/`, `gadget/math/`, `gadget/training/`, `gridrl/`, `util/`) so
  each test module gets a fully-qualified, collision-free name. No test
  file *contents* were modified -- this is a structural/packaging fix,
  not a change to any test's assertions.

## Unresolved problems

None. All chapter-3 tests pass; no `xfail`/`skip` markers were added or
needed.

## Final ch3 test run

```
cd C:/PythonCode/relexp-python && python -m pytest tests/chapters/ch3 -v
```

**98 passed, 0 failed.**

Full repository test suite (`pytest tests -q`, after the `__init__.py`
collection fix above, confirming no regressions to chapter 2 or core):
**211 passed, 0 failed** (one benign `RuntimeWarning: More than 20
figures have been opened...` from Matplotlib, since neither this test
suite nor ch2's closes figures between tests -- not a failure, and
consistent with ch2's own existing test style).
