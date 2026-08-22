# Chapter 5 Review (python-reviewer)

Inputs read: `ch5-analysis.md`, `ch5-conversion-notes.md`, `ch5-test-notes.md`
(no `ch5-fix-log.md`, none needed). Java reference read directly for the
domain algorithm (`StatePolicyEvaluationMc`, `StateActionPolicyEvaluationMc`,
`EpisodeGenerator`, `ExperiencesInfo`), all three runners
(`RunnerPolicyEvaluationWalk`, `RunnerPolicyEvaluationDice`,
`RunnerPlotErrorVersusIterationForSplittingPath`), the two heat-map
factories, and `StateActionMemoryDice`, and cross-checked against the
corresponding Python files.

### Overall status: PASS

### Test status

* `pytest tests/chapters/ch5/ tests/core/gadget/math/test_moving_average.py -q`
  -> **166 passed**, 0 failed.
* `pytest tests/ -q` (full repo) -> **612 passed**, 0 failed on this run
  (the previously-reported single ch4 flake did not reproduce here;
  consistent with it being pre-existing/unrelated flakiness, not a ch5
  regression).
* Spot-read the core algorithm tests and the domain implementation and
  confirmed the backward discounted-return accumulation, first-visit
  check (earliest forward index, re-scanned per backward step), the
  PRE-update error-recording convention, and the episode/iteration-indexed
  (not step-indexed) learning rate all match Java's
  `StatePolicyEvaluationMc.java` / `ExperiencesInfo.java` /
  `EpisodeGenerator.java` line-for-line in structure.

### Runner status

All 3 Java runners under `src/run/java/ch5` have a corresponding, working
Python runner under `run/ch5`. Ran all three at full Java book-scale
directly (not just via the test suite):

* `runner_policy_evaluation_walk.main()` -> converged values
  `x=2: -0.484, x=3: -0.0, x=4: 0.49` (Java's own test asserts
  `-0.5/0.0/0.5` within tolerance `1e-1` — matches).
* `runner_policy_evaluation_dice.main()` -> 14,929 error entries, two
  heat-map axes + one error-curve axis returned.
* `runner_plot_error_versus_iteration_for_splitting_path.main()` ->
  60,151 MC error entries / 10,000 TD error entries (comfortably clears
  the ">=10,000" assumption flagged in the analysis), both curves plotted.
* Total wall time for all three at full scale: ~1.8s, matching the
  conversion notes' ~1.5s figure.
* No import errors, no missing objects, no crashes.

### Plotting status

Compared each plot's semantic meaning against its Java counterpart:

* Walk heat map: single real row of state values over x=1..5, framed
  visually instead of Java's `x+(y-1)*100` padding trick — same data,
  reasonable simplification, matches `HeatMapWithTextFactoryWalk`.
* Dice heat maps: two per-action grids, y=count (0-1), x=sum (0-6),
  invalid `(sum,count)` cells shown as "." — matches
  `HeatMapWithTextFactoryDice` cell semantics exactly, including axis
  labels ("x"/"y", which Java itself uses literally via
  `.withXAxisLabel("x").withYAxisLabel("y")`, so this is not a
  simplification but a literal match).
* Error-vs-iteration charts: dice runner uses x-label "Fit" (matches
  Java's `ManyLinesFactory.xLabel("Fit")`); splitting comparison runner
  uses x-label "Iteration" with legend "Monte carlo"/"Policy evaluation"
  (matches Java's `addLine("Monte carlo", ...)` / `addLine("Policy
  evaluation", ...)` exactly, including capitalization). Both smoothed
  with the matching `MovingAverage` window sizes (2500, 100).
* No omitted plots; no mismatched series.

### Findings

None rise to a level worth reporting. This chapter's translation is
unusually clean: every one of the five specifically-flagged Java risk
areas is handled with the documented, correct choice, verified directly
against Java source during this review:

1. `GridParametersWalkFactory`'s `.xMax(1).xMax(5)` typo — Python uses
   the semantically-intended `x_min=1`, with the Java typo documented in
   the module docstring rather than silently reproduced or silently
   fixed without comment.
2. `StartStateSupplierWalk`'s exclusive-upper-bound RNG range — Python
   uses `random.randrange(2, 4)` (not `randint`), correctly preserving
   that x=4 is never a start state.
3. `PolicyDice`'s `prob_random_action=1.0` — Python uses `random.random()
   < 1.0` (Python's `random.random()` is `[0,1)`, matching Java's
   `Math.random()`), so the greedy branch is correctly left unreachable,
   not "fixed" into real epsilon-greedy behavior.
4. `EnvironmentSplittingMc.name()` returning `"splitting"` while `.NAME`
   is `"Splitting"` — reproduced exactly and documented in the module
   docstring as an inert, reported (not unified) Java inconsistency.
5. Dice runner's Java heat-map save-path bug (`ch9()` instead of
   `ch5()`) — correctly identified as inapplicable to the Python port
   (no per-chapter save-path config exists here) rather than propagated
   or silently worked around without mention.

No missing files, no duplicated core code, no accidental core/chapter
boundary violations, no circular imports, no dead code, and no naming
inconsistencies were found across the domain/implem/factory/plotting/
runner layers.

### Final recommendation

Ship as-is. This is a faithful, runnable, well-documented Python port of
chapter 5's Monte Carlo framework and all three examples (walk, dice,
splitting), with the Java reference's known quirks and bugs deliberately
preserved-and-documented rather than silently changed. No fixes were
needed or applied during this review.
