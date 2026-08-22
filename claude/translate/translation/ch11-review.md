# Chapter 11 Review (python-reviewer)

## Overall status

**PASS WITH ISSUES**

The core RL algorithm (n-step actor-critic with a Gaussian-policy RBF
actor and RBF critic), environment physics, reward logic, update ordering,
and all plotting/runner semantics are faithfully and carefully translated
from Java, and were independently re-verified against the Java source in
this review (not just trusted from the conversion notes). The only issue
found is one flaky (non-deterministic) test that was newly added during
the Python port (no Java equivalent) and fails roughly half the time it
is run, due to an incorrect probabilistic assumption ("always fails").
This does not indicate any bug in the production RL code.

## Test status

Ran `python -m pytest tests/chapters/ch11 tests/core -q`:

* **357 passed, 2 failed** (out of 359) on this run.
* Failures: `test_agent_evaluator.py::test_fraction_fails_is_one_for_an_untrained_zero_weight_agent`
  and `::test_fraction_fails_uses_the_given_start_state_supplier_override`,
  both asserting `fraction_fails(10) == pytest.approx(1.0)`. Re-running
  the suite may pass or fail depending on random draws (confirmed flaky,
  see Finding 1). This is why the conversion notes reported "359 passed,
  0 failed" on the chapter-converter's original run — it simply got a
  lucky seed.
* All 234 `tests/core` tests pass, unaffected.
* `TestMultiStepResultsGenerator`'s ported CSV-derived numeric cases (the
  algorithmic ground truth for the chapter) all pass, as do
  `test_training_data_creator.py`'s "stale precomputed advantage" pinning
  tests and `test_trainer_lunar_multi_step.py`'s end-to-end smoke test.

## Runner status

All 4 non-animation Java runners have Python equivalents under `run/ch11/`
and were smoke-executed directly (outside pytest, small workloads) in
this review, all succeeding:

* `runner_trainer_lunar_multi_step.main(step_horizon=2, n_episodes=5, n_evals=3, show=False)` — trains, produces progress axes, heat-map axes, a fraction-fails value, and 3 simulation axes.
* `runner_step_horizon_evaluator.main(n_episodes=5, n_evals_per_n=1, n_max=2, show=False)` — produces a `{n_steps: [returns]}` dict and a plot axis.
* `runner_acceleration_vs_action_plotter.main(show=False)` — pure physics plot, no agent.
- `runner_kernels_plotter.main(show=False)` — kernel-grid scatter.

`RunnerTrainerLunarAnimation` correctly has no Python counterpart
(animation explicitly out of scope per `CLAUDE.md` and prior chapters'
precedent); confirmed no `animation`/`deprecated` files leaked into
`src/chapters/ch11` or `run/ch11`.

## Plotting status

Compared each plot's semantic content against the Java originals directly:

* Training-progress curves (RETURN/STD_ACTOR/TD_BEST_ACTION/GRADIENT_ACTOR_MEAN) — episode index x-axis, matches `LunarTrainerPlotter`.
* 3 heat maps (Force/Acceleration/Value) — x="Speed (m/s)", y="Position (m)", matches `PlotterHeatMapsAgent`'s axis convention (data array is `[y][spd]`, chart axes are speed/position) exactly, including the deliberate "Force" title left unit-free rather than perpetuating Java's `"Force (N)"` label on kN-scaled data.
* `AgentEvaluator.plot_simulation` — Acceleration/Speed/Position vs time, one shared axis, 3 legend entries — matches Java's single-chart, 3-line convention.
* `ChangingHorizonPlotter` — x="N - Step horizon", y="Average return", scatter with error bars. Error-bar magnitude uses `(max-min)/2` (half-range) rather than Java's literal `max-min`, a documented, defensible design choice (see `ch11-conversion-notes.md`); flagged again here per the analysis's request but not treated as a defect.

No expected plot was omitted.

## Findings

1. **[High severity, low effort] Flaky test: `test_agent_evaluator.py`'s two `fraction_fails(...) == 1.0` assertions are not actually deterministic.**
   `StartStateSupplierRandomHeightZeroSpeed` draws `y` uniformly over the
   *entire* `[y_surface, y_max] = [0, 5]` range with zero initial speed.
   Verified by direct simulation in this review: roughly **5-8% of
   episodes actually land successfully** (not fail) with a zero-weight
   agent, because a sufficiently low starting height lets the lander
   touch down before free-fall gravity (`g=1.62`) builds up enough speed
   to exceed `spd_limit_crash=1.0`. With `N_EVALS=10` independent draws
   per test and the assertion requiring *all 10* to fail, the test's
   true failure rate is roughly 40-55% per run (confirmed by both a
   200k-episode Monte Carlo estimate and an actual observed test failure
   in this review's run). This is a new test added during the Python
   port (no Java equivalent exists for `AgentEvaluator`), so it is a
   test-writing defect, not a production-code or translation-fidelity
   issue — the underlying physics/RL code is correct.
   **Fix**: either (a) loosen the assertion to a realistic threshold
   (e.g. `fraction_fails(...) >= 0.8`) reflecting "almost always fails"
   rather than "always", or (b) change the fixture's start-state supplier
   to a narrower height band that structurally cannot produce a
   sub-`spd_limit_crash` landing on the first steps (e.g. start height
   bounded away from 0), or (c) increase `N_EVALS` and assert a rate
   rather than exact 1.0. Option (a) is the smallest change.

2. **[Low severity, no fix needed — informational] Error-bar convention in `ChangingHorizonPlotter` intentionally diverges from Java's literal rendering.**
   Java's XChart draws `max-min` as a symmetric error magnitude in each
   direction (visual total height `2*(max-min)`); the Python port uses
   `(max-min)/2` so the visual total height is `max-min`. This was a
   pre-flagged, documented ambiguity (`ch11-analysis.md` section 10) and
   the test-writer's choice is reasonable and clearly documented in both
   the test file and `changing_horizon_plotter.py`'s docstring. No action
   required; noting only for visibility per the review's plotting-check
   requirement.

3. **[Informational — no defect] `PlotterHeatMapsAgent`'s Java "Force (N)" title vs. kN data.**
   Java's Force heat-map title says `"Force (N)"` but the underlying
   plotted quantity (`agent.readActor(s).mean()`) is in kN, a pre-existing
   Java-side label inconsistency. The Python port sidesteps this by
   titling the chart simply `"Force"` (no unit), which is a reasonable,
   already-deliberated resolution (`ch11-conversion-notes.md`). No change
   recommended.

No other correctness, structural, dependency, or duplication issues were
found. Cross-checked directly against Java source: `EnvironmentLunar`
(physics/reward/terminal logic — exact match, including the independent
`isFail`/`isSuccess` additive-term subtlety), `AgentLunar`
(action-sampling, gradient computation collapsing `MeanAndLogStd` into a
single `NormalDistributionGradientCalculator.gradient` call — confirmed
algebraically sound and confirmed nothing else needs raw `logStd`),
`MultiStepResultsGenerator` (off-by-one bootstrap state, reward-window
clipping, no-bootstrap-past-episode-end — exact match),
`TrainingDataCreator` (critic fit error = clipped advantage, not a fresh
`value_target - V(s)` — exact match, deliberately preserved),
`TrainerLunarMultiStep` (generate-all-targets-up-front-then-fit-in-order
— exact match), `RbfMemoryFactory`/`RadialBasisAdapter` (position-before-
speed kernel/input ordering, consistent across actor and critic — exact
match), `ProgressMeasuresFactory` (the `grad_mean`/`grad_mean_clipped`
duplication is preserved as Java has it, not "fixed"). No dead code,
unnecessary imports, chapter-code-in-core, or core-code-duplicated-in-
chapter issues found; `deprecated`/`animation` Java packages correctly
excluded from the Python port.

## Final recommendation

Chapter 11 is ready to use as the Python equivalent of the Java book code
**after Finding 1 is addressed** (a small, low-risk test-only change —
loosen or restructure the `fraction_fails == 1.0` assertions in
`tests/chapters/ch11/test_agent_evaluator.py`). The production
implementation itself (algorithm, physics, plotting, runners) is faithful,
runnable, and understandable, and needs no further changes.
