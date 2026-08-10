# Chapter 4 Review (python-reviewer)

## Overall status

**PASS**

## Test status

Full suite: `python -m pytest tests -q` -> **446/446 passed** (3 repeated
runs during this review; also matches core-converter's/chapter-converter's
own reported 446/446). `tests/chapters/ch4` + `tests/core` in isolation:
**302/302 passed**.

One run during this review reproduced the documented statistical flakiness:
`test_trainers_road.py::test_ql_non_fail_state_learns_the_expected_value[0-0-↑--2.0]`
failed once (`-0.88` vs. expected `-2.0 ± 1`), then passed on 3/3 immediate
reruns of the same file. This is **not a translation bug**: `TestTrainersRoad.java`
(`LOW_TOL_VALUE = 1`) is verified to be the exact same real, unseeded
epsilon-greedy training with the identical tight tolerance in Java (no
fixed `Random` seed is used anywhere in the ch4 test/production Java
source — confirmed by searching for `new Random(` across the Java repo).
Java's own test is exposed to the same inherent flakiness; the Python
translation faithfully reproduces it rather than papering over it with a
looser tolerance. Per CLAUDE.md this is correctly left as-is.

No other failures observed across ~5 full-suite / targeted runs during
this review.

## Runner status

All four non-animated runners were both (a) exercised via
`tests/chapters/ch4/test_runner_smoke.py` (small-workload runs, checked
programmatically), and (b) independently re-run by hand in this review at
small scale to inspect actual output, not just assertions:

* `run/ch4/runner_plotter_grid_environment.py` — imports, builds all
  three environments, defaults to Treasure (`INDEX_ENVIRONMENT_TO_SHOW=2`
  in Java's `[Road, Cliff, Treasure]` order), produces a static
  layout heat-map `Axes`. Verified `main(environment=...)` also renders
  Road/Cliff on request.
* `run/ch4/runner_trainers_cliff.py` — trains Q-Learning + Sarsa
  (`main(n_episodes=30)` run by hand), produces 8 axes (4 per variant x 2
  variants), non-trivial `ProgressMeasures` returned for both variants.
* `run/ch4/runner_trainer_treasure.py` — trains low-/high-exploration
  variants, 8 axes produced.
* `run/ch4/runner_trainer_road.py` — trains all four Road variants
  (high-lr, low-lr, disc-0.9, stochastic-fail-reward), 16 axes produced
  (4 x 4 variants); the `disc_d9` variant is confirmed to actually carry
  `discount_factor=0.9` vs. the other variants' `1.0`.

No animated runners exist in Python, matching CLAUDE.md's explicit
"Animations are not required" and the correct omission of
`RunnerTrainerRoadAnimation`/`RunnerTrainerTreasureAnimation` Java
counterparts.

## Plotting status

Compared Java's `GridEnvironmentPlotter`/`GridAgentPlotter`/
`GridPlotShowAndSave`/`PlotterProgressMeasures` against their Python
counterparts line-by-line:

* Static layout heat map (`grid_environment_plotter.py`): same
  X/T/F/. cell classification (`(is_wall, is_terminal, is_fail)` ->
  label), same "no entry -> ." fallback as Java's `getOrDefault`.
* Policy/value heat maps (`grid_agent_plotter.py`): same
  `isNoDecisionCell = is_terminal OR is_wall` rule applied identically to
  BOTH the policy and the value grid (verified directly against Java's
  `GridAgentPlotter.getStringData`, not just the prose in the analysis
  notes).
* Progress curves (`progress_measures_plotter.py`): same plotted
  quantities (RETURN, TD_ERROR), same x-axis ("Episode"), same y-axis
  (the measure's description string), same non-empty-recorder
  precondition (raises, matching Java's `Preconditions.checkArgument`).
  The exact XChart `ErrorBandData`/`N_WINDOWS=10` smoothing algorithm is
  knowingly simplified to a rolling-window mean+/-std band in Matplotlib
  — an explicitly documented, reasonable judgment call (observable
  contract preserved; exact pixel/curve-shape fidelity was never a
  requirement per CLAUDE.md).
* `GridPlotShowAndSave`/`show_and_save_plots`: same 4-artifact-per-variant
  shape (policy, values, return curve, TD-error curve); Python correctly
  returns `Axes` objects instead of saving PNGs (no `ChartSaver`
  equivalent exists or is warranted, consistent with ch2/ch3 precedent).

## Comparison with Java behavior

Verified by direct line-by-line reading against the Java source (not just
the conversion notes' claims):

* **Agents** (`AgentQLearningGrid`, `AgentSarsaGrid`): both
  `calculate_value_target` implementations match Java exactly, including
  Q-Learning's off-policy max-bootstrap vs. Sarsa's on-policy
  `action_next`-bootstrap and Sarsa's unconditional
  "action_next must be present" precondition (fires even for terminal
  experiences).
* **Trainers** (`TrainerOneStepTdQLearning`, `TrainerOneStepTdSarsa`):
  episode-loop ordering matches Java exactly, including Sarsa's
  "choose once before the loop, carry `a = a_next` forward" shape and
  Q-Learning's "choose immediately before each step" shape. Confirmed
  directly against Java source: **`TrainerOneStepTdQLearning.of` validates
  `is_correct_environment_names_for_parameters()` (raises); `TrainerOneStepTdSarsa.of`
  does not** — a real, pre-existing Java asymmetry, preserved as-is in
  Python (not silently "fixed").
* **Environments** (Cliff, Treasure, Road): all three `step()`
  implementations match Java exactly, including the three genuinely
  different reward-shaping rules (Cliff/Treasure: unconditional move
  reward every step; Road: move reward charged ONLY on N/S lane changes,
  confirmed against `EnvironmentRoad.getReward`), Treasure's
  wall-blocking fallback to the pre-move state, and Road's `x` always
  advancing regardless of the chosen action.
* **Informers/factories/start-state suppliers** (verified by a dedicated
  research pass in this review, confirmed against Java source): Treasure's
  per-state goal-reward function (`(4,0)->10 else 100`) is correctly
  modeled as a `Callable[[StateGrid], float]`, not a constant. Road's
  stochastic fail-reward correctly re-samples `Normal(mean, std)` on every
  call (no caching), with `std=0` correctly degenerating to deterministic
  `mean` via the same code path (no special-casing). All grid
  bounds/fail/goal/wall sets and reward constants across all three
  scenarios' factories match Java's numeric values exactly. All
  start-state suppliers correctly reproduce Java's
  `RandUtil.getRandomIntNumber(min, max)` = `[min, max)` exclusive-upper-
  bound semantics via `random.randrange(min, max)`, including preserving
  Java's own off-by-one call pattern (e.g. Cliff's supplier calls
  `random.randrange(y_min, y_max - 1)`, matching Java's
  `getRandomIntNumber(yMin, yMax-1)` call site exactly, not just the
  general semantics).
* **`TestTrainersRoad`'s "Sarsa" test uses `AgentQLearningGrid`, not
  `AgentSarsaGrid`**: confirmed directly against
  `TestTrainersRoad.java` (both `dependenciesQL` and `dependenciesSarsa`
  are built with `AgentQLearningGrid.of(...)`; only the trainer class
  differs). The Python test (`test_trainers_road.py`) translates this
  literally and documents it prominently in its module docstring, per
  CLAUDE.md's read-only/authoritative-for-behavior rule. Correct
  treatment.
* **`RoadRunnerFactory`'s `qlLowLearning` stale-decay-schedule quirk**:
  confirmed directly against `TrainerGridDependencies.java` (a Java
  `record` with Lombok `@With` — field-only, non-recomputing shallow
  copy) and `RoadRunnerFactory.produceDependencies()` (`qlLowLearning =
  baseDep.withTrainerParameters(...)`, which does not touch
  `lrAndProbRandDecay`). Python's `dataclasses.replace(base_dep,
  trainer_parameters=...)` has identical shallow-copy semantics, so the
  Python "low learning" variant inherits this exact behavior too. Also
  noted (not previously called out in the conversion notes): the same
  shallow-copy also leaves `counters` and `experiences` shared by
  reference across all four Road dependency variants derived from one
  `base_dep` — harmless in practice since the four variants are trained
  strictly sequentially and `reset_before_episode()` clears both at the
  start of every episode, but worth being aware of if a future chapter
  ever trains multiple variants concurrently or interleaved.
* **Core RL machinery** (`StateActionMemoryGrid.fit`'s clip-before-lr-
  update ordering, `ActionSelectorGrid`'s informer-order tie-break,
  `ProgressMeasuresExtractorGrid`'s td/td_best_action computed from the
  correct one of `agent.read`/`agent.read_value`, `ExperienceGrid`,
  `ProgressMeasureEnum`): all verified line-by-line against Java, all
  match. The `ProgressMeasureEnum` alias-collision fix (Java's `TD_ERROR`
  and `TD_BEST_ACTION` share the description string "TD error"; a naive
  Python translation using that string as the Enum value would have
  silently merged the two members via Python's value-based aliasing) is a
  genuinely good catch, not just a cosmetic detail — it would have
  silently broken the TD_BEST_ACTION trajectory if missed.

## Findings

No blocking or correctness-affecting issues were found. The two ranked
items below are minor documentation/awareness notes, not defects.

1. **Issue**: The shared-by-reference `counters`/`experiences` fields
   across `RoadRunnerFactory`'s four `dataclasses.replace`-derived
   dependency variants (and similarly Cliff's Q-Learning/Sarsa pair,
   Treasure's two exploration variants) are not explicitly documented
   anywhere, unlike the `lr_and_prob_rand_decay` staleness which is
   discussed at length. It is currently harmless (sequential training,
   per-episode reset), but a future chapter that trains variants
   concurrently, or that adds an `is_correct_environment_names_for_parameters()`-
   style check involving `counters`, would need to know this.
   **Severity**: low. **Effort**: ~5 minutes (a one- or two-sentence
   addition to `road_runner_factory.py`'s existing docstring, no code
   change). **Recommended fix**: extend the existing docstring note to
   mention that `counters`/`experiences` are likewise shared by
   reference, not just `lr_and_prob_rand_decay`.
2. **Issue**: `test_trainers_road.py::test_ql_non_fail_state_learns_the_expected_value`
   has real (Java-inherited) unseeded-training flakiness at `LOW_TOL=1`,
   observed once during this review's test runs. Not a bug — Java's own
   test has the identical property and the same tolerance — but worth
   being aware of for CI stability going forward (a rare, expected,
   non-actionable red run). **Severity**: low (informational).
   **Effort**: N/A — CLAUDE.md explicitly says not to widen tolerances to
   hide this. **Recommended fix**: none; if CI flakiness from this
   specific test becomes a recurring nuisance, consider a documented
   retry rather than a tolerance change (a judgment call for the project
   maintainer, not a translation defect).

## Final recommendation

Chapter 4 is **ready to use** as the Python equivalent of the Java book
code. All three scenarios (Cliff Walk, Treasure, Blocked Road Lane), both
control algorithms (Q-Learning, Sarsa), all core `gridrl`/
`learninggadgets`/`plotting_rl.progress_plotting` infrastructure, all four
non-animated runners, and all plotting are faithful, verified-against-
Java-source translations. The full test suite passes (446/446, with one
expected, Java-inherited flaky rerun observed and explained, not hidden).
Both discrepancies flagged by the converters
(`TrainerOneStepTdSarsa.of`'s missing validation vs. QL's; `TestTrainersRoad`'s
"Sarsa" test actually using `AgentQLearningGrid`) were independently
re-verified directly against the Java source in this review and are
confirmed to be genuine, pre-existing Java behavior, correctly preserved
rather than silently "fixed." The `RoadRunnerFactory.qlLowLearning`
stale-decay-schedule discrepancy was likewise independently re-verified
against `TrainerGridDependencies.java`'s Lombok `@With` semantics and
confirmed accurate. No unresolved issues remain.
