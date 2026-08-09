# Chapter 3 Review (python-reviewer)

## Overall status: PASS

Chapter 3's Python translation is faithful to the Java reference in
algorithm, state/action/reward semantics, learning-rule arithmetic, and
plotting meaning. All three specific behavioral claims made by the
core-converter/chapter-converter/test-writer were independently verified
against the actual Java source (not just trusted from the notes) and
found to be correct. All tests pass, both runners execute end-to-end and
produce the expected data/plots at small scale, and the ch2/ch3 pytest
test-collection fix is structurally sound.

## Test status

```
cd C:/PythonCode/relexp-python && python -m pytest tests -v
```

**211 passed, 0 failed, 1 warning** (matplotlib `RuntimeWarning: More
than 20 figures have been opened` — see Findings #1; not a test
failure).

Breakdown:
* `tests/chapters/ch3` alone: 98 passed.
* `tests/chapters/ch3` + `tests/core`: 165 passed.
* Full suite (`tests/chapters/ch2` + `tests/chapters/ch3` + `tests/core`): 211 passed.

No `xfail`/`skip` markers anywhere in the ch3-related suite. Test
collection across `tests/` succeeds with no basename-collision errors
(see Structure section).

## Runner status: PASS

Both Java runners have Python equivalents under `run/ch3/`, and both
were executed directly (Agg backend, small workloads):

* `run/ch3/runner_policy_evaluator_splitting_path.py::main(n_fits=200, policy="OPTIMAL"/"RANDOM", show=False)`
  — imports cleanly, builds `EvaluatorDependencies`, runs
  `PolicyEvaluatorSplittingPath.evaluate`, returns `(dependencies, ax)`.
  Observed: `error_list` length == `n_fits` as expected, memory grows to
  9 distinct written states (matches the 9 non-wall/non-split-adjacent
  reachable states), heat-map `Axes` has 18 text annotations (6x3 grid)
  and title `"splitting_path_valuesOPTIMAL"` / `"...RANDOM"`.
* `run/ch3/runner_logarithmic_decay.py::main(starts=[90,50,10], iteration_end=51, show=False)`
  — imports cleanly, returns an `Axes` with 3 lines, x-label
  `"Iteration"`, y-label `"Learning rate (%)"`, legend labels
  `["90.0", "50.0", "10.0"]` — exactly matching Java's
  `String.valueOf(double)` output (verified against
  `RunnerLogarithmicDecay.java`'s `String.valueOf(start)` with
  `START_LIST = List.of(90d, 50d, 10d)`).

Both runners deviate from Java by accepting parameters
(`n_fits`/`policy`/`starts`/`iteration_end`/`show`) instead of Java's
hard-coded static fields — this is a documented, required, and correct
translation decision (Java's runners are not otherwise testable at
small scale).

## Plotting status: PASS

* Heat map (`StateValueMemoryPlotter`): row=y/col=x indexing matches
  Java's `valueData[y][x]` exactly (verified against
  `StateValueMemoryPlotter.java::getStringData`); wall/terminal cells
  render `"."`, open cells render the 2-decimal rounded value; the
  Python translation correctly uses `imshow` + per-cell `ax.text`
  instead of Java's XChart `HeatMapChart`, preserving the "text-annotated
  heat map" semantics.
* Decay line chart: x = iteration 0..iteration_end-1, y =
  `LogarithmicDecay.calc_out(t)` per line, one line per start value,
  axis labels and legend labels match Java exactly (including the
  `"90.0"` vs `"90"` string-formatting nuance, correctly resolved in
  favor of the Java source per CLAUDE.md's doc-vs-code precedence rule).
* No PNG file is written to disk by either runner (Java's
  `ChartSaver`/`ConfigFactory` infra was deliberately not translated).
  This is consistent with chapter 2's own precedent (grepped: no
  `savefig`/`.png` anywhere in `run/ch2` or `src/chapters/ch2`) and is
  explicitly documented as a deliberate decision in
  ch3-conversion-notes.md — not a chapter-3-specific gap.

## Verification of the three flagged behaviors (checked against Java source directly)

1. **Runner's diagnostic `error_list` uses the POST-update residual.**
   Confirmed in `PolicyEvaluatorSplittingPath.java`:
   `d.errorList().add(Math.abs(valueTar - d.memory().read(state)))` is
   called *after* `d.memory().fit(state, valueTar, lr)` already wrote
   the new value. Python's
   `src/chapters/ch3/implem/policy_evaluator_splitting_path.py` (line
   47-48) preserves this exactly: `d.memory.fit(...)` then
   `d.error_list.append(abs(value_tar - d.memory.read(state)))`. Correct.
2. **`StateValueMemoryGrid.fit` returns the PRE-update TD error.**
   Confirmed in `core/gridrl/StateValueMemoryGrid.java`: `err = valueTar
   - valOld` is computed and returned *before* `write(...)` is called.
   Python's `src/core/gridrl/state_value_memory_grid.py::fit` matches
   line-for-line (`err = value_tar - val_old` before `self.write(...)`).
   Correct — and correctly distinguished from finding #1 (a chapter-level
   quirk, not a core-level one).
3. **Learning rate is effectively constant 0.01.** Confirmed in
   `EvaluatorDependenciesFactory.java`: `LEARNING_RATE =
   Pair.create(0.01, 0.01)` (start == end), fed into
   `LogarithmicDecay.of(0.01, 0.01, nFits)`. Python's
   `evaluator_dependencies_factory.py` uses
   `LEARNING_RATE_START = LEARNING_RATE_END = 0.01` identically, and
   `LogarithmicDecay.calc_out` is a straight line-for-line translation of
   the Java closed-form formula (`C = ln(out_start)`, `gamma =
   -ln(max(SMALL,out_end)/out_start)/time_end`). Correct, and not
   "fixed" to look like real decay.

## Structure review

* All chapter-3 files listed in ch3-analysis.md's suggested file plan
  exist under `src/chapters/ch3/{implem,policies,factory,plotting}`,
  `src/core/gridrl/`, `src/core/gadget/math/logarithmic_decay.py`,
  `run/ch3/`, and `tests/chapters/ch3/` + `tests/core/gridrl/` +
  `tests/core/gadget/math/`. No missing files found relative to the
  planned/analyzed scope.
* No chapter-specific logic found duplicated into `src/core`, and no
  shared/core logic duplicated into `src/chapters/ch3` — grid mechanics
  (`StateGrid`, `ActionGrid`, `StepReturnGrid`,
  `InformerGridParamsI`/`EnvironmentGridI`/`StartStateSupplierGridI`,
  `StateValueMemoryGrid`) live in `core/gridrl`; chapter-3-only concerns
  (the splitting-path grid layout, its informer/environment, its two
  policies, its evaluator loop, its plotting) stay in `chapters/ch3`.
* `core.gridrl` only implements the subset chapter 3 needs (no
  `StateActionGrid`/`TrainerGridI`/etc. from later chapters) — correct
  per CLAUDE.md's "do not translate unrelated core code."
* `Protocol` vs `ABC` choice is defensible and consistent:
  `InformerGridParamsI` is an `ABC` because it must supply real shared
  default-method logic (`is_terminal`, `validate_state_and_action`,
  `validate_terminal_state`); `EnvironmentGridI`/`StartStateSupplierGridI`/
  `SplittingPathPolicyI` are `Protocol`s since Java's equivalents have no
  default logic. This matches Java's own interface-with-defaults vs.
  plain-interface split exactly.
* **`tests/` `__init__.py` fix, independently verified**: reproduced the
  original `test_plotting.py`/`test_runner_smoke.py` basename collision
  by checking that both `tests/chapters/ch2/` and `tests/chapters/ch3/`
  contain same-named files, and confirmed `__init__.py` now exists in
  every relevant package directory (`tests/__init__.py`,
  `tests/chapters/__init__.py`, `tests/chapters/ch2/__init__.py`,
  `tests/chapters/ch3/__init__.py`, `tests/core/__init__.py`, and all of
  `tests/core/{gadget,gadget/math,gadget/training,gridrl,util}/__init__.py`).
  Ran `pytest tests -q --collect-only`: 211 tests collected cleanly with
  no `import file mismatch` errors. This is a correct, complete,
  non-invasive structural fix — no test file contents were altered.
* `claude/conftest.py`'s `sys.path` bootstrap does not conflict with the
  `__init__.py` additions (it operates independently, inserting the repo
  root onto `sys.path`); root `pyproject.toml`'s
  `[tool.pytest.ini_options] pythonpath = ["."]` already makes `src`/`run`
  importable when pytest is invoked from the repo root as instructed, so
  the conftest is redundant in that invocation pattern but harmless
  (pre-existing from the chapter-2 translation, out of ch3's scope).

## Findings

1. **[Low severity / low effort] Matplotlib figures are never closed,
   producing a real (if currently harmless) resource-leak pattern that
   will worsen as chapters 4-14 add more plotting tests.**
   `src/chapters/ch3/plotting/state_value_memory_plotter.py::plot()` and
   `src/chapters/ch3/plotting/logarithmic_decay_plotter.py::plot_logarithmic_decay()`
   both call `plt.subplots()` whenever no `ax` is passed in, and neither
   the test suite nor either runner's `main()` ever calls `plt.close()`.
   Running the full suite already trips
   `RuntimeWarning: More than 20 figures have been opened` (211 tests,
   ch2+ch3 combined). Not a correctness bug — same pattern already
   exists in ch2 — but worth fixing now before it compounds across
   chapters 4-14. Fix: add a `plt.close("all")` autouse fixture in a
   shared `conftest.py`, or close figures at the end of each plotting
   test.

2. **[Low severity / low effort] Misleading circular-import justification
   in `src/chapters/ch3/implem/start_state_suppliers.py`.** Both the
   module docstring and ch3-conversion-notes.md justify importing
   `environment_parameters_splitting_factory` *inside*
   `get_start_state()` (rather than at module scope) as necessary "to
   avoid a module-import cycle (`factory` -> `implem` -> `factory`)".
   Verified empirically: no such cycle exists.
   `environment_parameters_splitting_factory.py` only imports from
   `implem.environment_parameters_splitting` (not
   `implem.start_state_suppliers`), and both `implem/__init__.py` and
   `factory/__init__.py` are empty, so a module-level import in
   `start_state_suppliers.py` works without error (confirmed by
   importing both modules directly in that order). Not a functional bug
   — the local import is harmless — but the stated rationale is
   incorrect and could mislead whoever extends this pattern for chapters
   4-7's `gridrl`-based start-state suppliers. Fix: either move the
   import to module scope, or correct the comment to say it's a stylistic
   choice rather than a required cycle-breaker.

3. **[Informational, not a defect] No PNG file is written to disk by
   either runner**, unlike Java's `ChartSaver`/`ConfigFactory`-based
   `plotAndSaveStateValues`/`saveXYChart`. This is consistent with
   chapter 2's own precedent (no `run/ch2` or `src/chapters/ch2` file
   calls `savefig`), and is explicitly documented as a deliberate,
   reasoned decision in ch3-conversion-notes.md (no test in the repo
   checks for a saved file). Noted only for completeness — a reader
   trying to reproduce the exact `splitting_path_valuesOPTIMAL.png`
   artifact from the book won't get one from the Python runner, though
   the same data/plot is available interactively via `show=True` or the
   returned `Axes`.

No RL-correctness, dependency, or duplication issues were found.

## Final recommendation

**PASS.** Chapter 3 is ready to stand as-is. The two low-severity
findings (#1 figure-closing hygiene, #2 an inaccurate but harmless
comment) are minor cleanup items worth a follow-up pass — ideally before
chapters 4-7 extend `core/gridrl` and copy the same patterns — but do not
block considering chapter 3 complete. RL algorithm behavior, the three
specifically-flagged Java quirks, structure, runners, and plotting all
verified correct against the Java reference.
