# Chapter 10 Review -- python-reviewer

## Overall status

**PASS**

## Test status

```
MPLBACKEND=Agg python -m pytest tests/chapters/ch10/ tests/core/ -q
```
-> **350 passed** (verified independently during this review).

```
MPLBACKEND=Agg python -m pytest tests/ -q
```
-> **1231 passed, 1 skipped** (full-repo regression, verified independently
during this review; the previously-observed pre-existing
`tests/chapters/ch8/test_correct_policy_when_trained.py` flake did not
reproduce on this run -- consistent with it being an unrelated,
non-deterministic ch8 test, not a chapter-10 regression).

Spot-checked the two highest-risk correctness points by reading source
directly (not just trusting green tests):
* `TrainerBandit.train`/`TrainerCannon.train` update-ordering (probs/
  grad-log computed pre-update; cannon's `base` updated after the memory
  update using the pre-update `return - base` and the same episode's
  decayed `lr`) -- both match `TrainerBandit.java`/`TrainerCannon.java`
  line-for-line.
* `AgentParametersCannon._log`'s `std<=0 -> -inf` special case (a
  documented, deliberate deviation from Python's `math.log` raising on
  non-positive input, needed to match Java's IEEE-754 `Math.log(0.0) ==
  -Infinity`) -- correct and load-bearing for `MemoryCannon.clip()`'s
  `no_clipping`/`clip_in_0_and_45_degrees` presets.

## Runner status

All three non-animation Java runners under
`C:/JavaCode/relexp-java/src/run/java/ch10` have Python equivalents under
`run/ch10`, and all three were smoke-run directly during this review
(`MPLBACKEND=Agg`, reduced workloads):

* `run/ch10/runner_trainer_bandit.py` -- `main(n_episodes=30, show=False)`
  ran cleanly; produced 3 axes with labels "Episode"/"Return",
  "Episode"/"Probability left", "Episode"/"Grad. log left"; recorder size
  30 as expected.
* `run/ch10/runner_trainer_cannon.py` -- `main(n_episodes=25, show=False)`
  ran cleanly; produced 6 axes (RETURN_MINUS_BASE, "Base (m)", "Angle",
  "Distance (m)", "Mean angle (Degrees)", "Std. angle (Degrees)");
  recorder size 25 as expected.
* `run/ch10/runner_cannon_distance_plotter.py` -- `main(n_points=20,
  show=False)` ran cleanly; axes labeled "Angle (Degrees)"/"Distance (m)".
  Confirmed it does **not** reproduce Java's `ch11()` output-path bug
  (Python plotting returns `Axes`, no save-path concept at all).

`RunnerTrainerBanditAnimation`/`RunnerTrainerCannonAnimation` were
correctly skipped (animations not required per `CLAUDE.md`); their
non-animated `train()` behavior is exercised by the ported trainers/tests.

## Plotting status

Compared Python axis labels/semantics against
`MeasuresBanditEnum.java`/`MeasuresCannonEnum.java` directly: descriptions
match verbatim, including Java's inconsistent unit-labeling quirks (e.g.
`"Angle"` has no unit suffix while `"Base (m)"`/`"Distance (m)"` do,
`"Mean angle (Degrees)"` capitalizes "Degrees") -- these were faithfully
preserved rather than "fixed," which is correct per the review's own
data-vs-styling distinction. Radians-to-degrees conversion is applied to
exactly the same three measures (ANGLE/MEAN/STD) as Java, and only those.
X-axis is "Episode" throughout, matching Java's error-band-over-episode
convention. The bandit's `filter=False` (raw) vs. `filter=True`
(moving-average band) split matches `ofNoFiltering`/`ofFiltering` usage
exactly per runner.

## Findings

1. **(Info, not a defect) `GRADLOGRIGHT` intentionally diverges from
   Java's `1 - gradLogRight`.** Confirmed as a deliberate, well-documented
   deviation (module docstring in `measures_bandit_enum.py`, decision
   recorded in `ch10-analysis.md`/`ch10-test-notes.md`) fixing a likely
   Java copy-paste bug (a gradient value has no meaningful
   "1-minus" complement the way two summing-to-1 probabilities do). No
   action needed; flagging only so a reviewer aware of literal-parity
   expectations sees it was a conscious choice, not an oversight.
2. **Low severity / trivial effort -- matplotlib figure-count warning
   during the test suite.** `tests/chapters/ch10/test_runner_smoke.py`'s
   cannon-runner smoke test (and the reviewer's own smoke run) trips
   `RuntimeWarning: More than 20 figures have been opened` because
   `plot_error_band_cannon`/`plot_error_band_bandit` call
   `plt.subplots()` without the caller closing figures between runner
   calls or test cases. Cosmetic only (does not affect correctness or
   fail tests), but a one-line `plt.close("all")` in the runner-smoke
   test's teardown (or an `ax=` reuse pattern) would silence it. Not
   chapter-10-specific -- same pattern likely exists in earlier chapters'
   smoke tests -- so low priority to fix here alone.
3. **(Info) `TrainerBandit.train`'s `experiences.index(experience)`
   pattern is preserved from Java's `experiences.indexOf(experience)`.**
   Correct and harmless (single-element list), but a Python reader
   unfamiliar with the Java source might wonder why `t` isn't just
   `enumerate`'d. No fix needed -- flagging only as a very minor
   readability note, consistent with `CLAUDE.md`'s "keep the
   implementations easy to compare" guidance outweighing idiomatic
   purity here.

No correctness, structural, dependency, or test-coverage issues were
found beyond the above. Specifically verified clean: no circular imports,
no unused imports (`from __future__ import annotations` aside), no
chapter-11-or-later leakage into `src/chapters/ch10`/`run/ch10` (the only
`ch11` string match in the chapter-10 tree is the documented bug-note
comment in `runner_cannon_distance_plotter.py`'s docstring), no shared
core logic duplicated into chapter-10 packages, no dead code, and the
sampler-unification (`NormalSampler.of(mean, std).generate_sample()`
reused for `AgentCannon.choose_action()` instead of porting a second,
near-duplicate `NormDistributionSampler` class) and log-std clip-bound
precomputation are both implemented exactly as `core-converter`/
`chapter-converter` documented deciding.

## Final recommendation

Chapter 10 is **ready to use** as the Python equivalent of the Java book
code for chapter 10 (bandit and cannon policy-gradient examples). All
algorithmic behavior (softmax/Gaussian policy gradients, gradient
clipping order, log-std parameterization, decaying learning rate,
moving-average baseline with its exact update-ordering) was verified
against Java source directly and matches. All tests pass (350 chapter+core,
1231 full-repo), all three relevant runners execute correctly and produce
the expected plots with correct semantics, and every deliberate deviation
from literal Java behavior is documented and justified. The three findings
above are optional polish items, not blockers.
