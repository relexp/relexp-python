# Chapter 7 Conversion Notes (core-converter)

Core-scope pass only. No `src/chapters/ch7`, `run/ch7`, or test files were
created or modified.

## Core files translated

None -- no new core functionality was required. Every core dependency
chapter 7 needs was already present in `src/core/`, confirmed by direct
inspection (matching both `ch7-analysis.md` section 4 and
`ch7-test-notes.md`'s "Core coverage" section):

* `src/core/gridrl/trainer_grid_dependencies.py` -- `TrainerGridDependencies`
  already exposes every method the ch7 trainer needs (`get_start_state`,
  `is_terminal`, `choose_action`, `take_action`, `learning_rate`,
  `update_agent_memory_from_experience`,
  `not_terminal_state_and_not_too_many_steps`, `increase_step_counter`,
  `reset_before_episode`, `get_nof_episodes`, `max_nof_steps`). No changes
  needed.
* `src/core/gridrl/trainer_grid_parameters.py` -- `penalty_action_correction`
  field already exists (core default `1.0`; chapter 7's factory will set it
  to `-1.0` at the chapter level, not here).
* `src/core/gridrl/state_action_memory_grid.py` -- `.read`/`.write`, exactly
  what the ch7 penalizer needs to read/overwrite `Q(state, action_agent)`
  directly.
* `src/core/plotting_rl/progress_plotting/progress_measures.py` --
  `ProgressMeasures.n_memory: Optional[int] = None` already present.
* `src/core/plotting_rl/progress_plotting/progress_measure_enum.py` --
  `ProgressMeasureEnum.SIZE_MEMORY` already present (description
  `"Memory size"`).
* `src/core/plotting_rl/progress_plotting/recorder_progress_measures.py` --
  `_EXTRACTORS` already maps `SIZE_MEMORY -> float(pm.n_memory)`.

Verified this directly: `python -m pytest tests/core -q` -> **187 passed**
(before and after this pass -- unchanged), and
`python -m pytest tests/chapters/ch7 -q` collection now fails with exactly
one error class across all 9 test modules --
`ModuleNotFoundError: No module named 'src.chapters.ch7'` -- confirming no
core-level gap remains; every remaining ch7 failure is chapter-scoped
(production code under `src/chapters/ch7` doesn't exist yet), for
`chapter-converter` to address next.

## Existing core functionality reused (no changes)

* `src/core/gridrl/` -- `state_grid.py`, `action_grid.py`,
  `state_action_grid.py`, `step_return_grid.py`, `experience_grid.py`,
  `environment_grid.py`, `informer_grid_params.py`, `agent_grid.py`,
  `agent_grid_parameters.py`.
* `src/core/learninggadgets/` -- `lr_and_prob_rand_decay.py`,
  `step_and_epis_counter.py` (decay-to-10%-of-start schedules chapter 7's
  factory will parameterize; core itself needs no change).

## Python-specific decision: promoting `error_band_plotter`

`ch7-analysis.md` section 10 flagged that
`src/chapters/ch6/plotting/error_band_plotter.py`'s `plot_error_band(ax,
x_values, means, stds, label=None)` is structurally exactly what chapter
7's sweep runner (`RunnerHardCodedFailAvgReturnVsLearningRateAndProbRandom`)
needs, and asked core-converter to decide whether to promote it to
`src/core/` now that a second chapter needs it, per `CLAUDE.md`'s "Do not
duplicate shared core functionality."

**Decision: promoted.** Reasoning:

* The function has no chapter-6-specific content at all -- it's a generic
  mean+/-std-vs-swept-x-axis plotter, and a second independent consumer
  (chapter 7) is a reasonable, unambiguous trigger for promotion rather
  than duplication.
* Duplicating it under `src/chapters/ch7/plotting/` would directly violate
  `CLAUDE.md`'s "Do not create chapter-local copies of shared core
  functionality."
* Importing it cross-chapter (`from src.chapters.ch6.plotting...`) from
  chapter 7 would be architecturally odd given the project's
  chapter-isolation framing and would leave chapter 7 depending on chapter
  6's package tree for something with no chapter-6-specific meaning.

**What was done:**

* Added `src/core/plotting_rl/error_band_plotter.py` -- the canonical
  implementation (byte-identical logic to the prior chapter-6 module;
  module docstring reworded to describe it as generic sweep-plotting
  infrastructure rather than chapter-6-specific).
* Reduced `src/chapters/ch6/plotting/error_band_plotter.py` to a two-line
  re-export (`from src.core.plotting_rl.error_band_plotter import
  plot_error_band`) so every existing chapter-6 import path (two runners:
  `run/ch6/runner_plot_error_state10_versus_nsteps_and_learning_rate_splitting.py`,
  `run/ch6/runner_trainer_state_predictor_splitting.py`; and
  `tests/chapters/ch6/test_plotting.py`) keeps working unchanged --
  **no chapter-6 runner or test file was modified**, only the chapter-6
  plotting module itself (a production file, not a test), consistent with
  the instruction to leave test files untouched.
* Verified `python -m pytest tests/chapters/ch6 -q` still gives **117
  passed, 1 skipped** (identical to the pre-promotion baseline) and both
  `from src.core.plotting_rl.error_band_plotter import plot_error_band`
  and `from src.chapters.ch6.plotting.error_band_plotter import
  plot_error_band` resolve to the same function.

`chapter-converter` should import `plot_error_band` for chapter 7's sweep
runner directly from `src.core.plotting_rl.error_band_plotter` (the
canonical location), not from the chapter-6 shim.

## Unresolved dependencies

None. Every core-level piece chapter 7 needs is present and verified
working. The remainder of chapter 7 (domain: `safety_layer`,
`fail_learner`, `trainer`; `factory/`; `plotting/`; `run/ch7/`) is entirely
chapter-scoped per `ch7-analysis.md` section 4/9 and is `chapter-converter`'s
responsibility, not core-converter's -- nothing in that list belongs in
`src/core`.

---

## chapter-converter pass

### Chapter files translated (`src/chapters/ch7/`)

```
domain/
  safety_layer/
    fail_state_action_memory.py   # FailStateActionMemory
    safety_layer.py                # SafetyLayer
  fail_learner/
    fail_learner.py                # fail_learner_passive / fail_learner_active (2 plain functions)
  trainer/
    experience_grid_corrected_action.py       # ExperienceGridCorrectedAction
    agent_memory_penalizer_corrected_action.py # AgentMemoryPenalizerCorrectedAction
    progress_measure_extractor_safe.py         # ProgressMeasureExtractorSafe
    trainer_one_step_td_q_learning_with_safety.py # TrainerOneStepTdQLearningWithSafety
factory/
  trainer_dependency_safe_factory.py  # treasure(...), treasure_for_test(), K_LEARNING_RATE_END, K_PROB_END
  safety_layer_factory_treasure.py    # produce(dependencies) -- 9 hard-coded fail pairs
plotting/
  progress_measure_plotter_raw.py     # plot_progress_measure_no_filtering, MANY_WINDOWS=100
  grid_plot_show_and_save_safe.py     # show_and_save_plots -- 5 axes (policy, values, RETURN, N_STEPS, SIZE_MEMORY)
```

`EpisodeInfoSafe` was not given its own module -- its two computations
(`sum_rewards`, `n_steps`) are folded directly into
`ProgressMeasureExtractorSafe.get_progress_measures`, since no test
exercises it in isolation and a separate one-purpose class added no value
in Python.

### Runners translated (`run/ch7/`)

```
runner_hard_coded_fail.py                                                  # RunnerHardCodedFail
runner_learned_fail.py                                                     # RunnerLearnedFail
runner_hard_coded_fail_avg_return_vs_learning_rate_and_prob_random.py      # Runner...AvgReturnVs...
```

Each `main(...)` follows the ch4/ch6 precedent: keyword-overridable
episode/sample counts (defaulting to the Java book-scale constants), a
`show: bool` to suppress `plt.show()`, and a return tuple matching what
`ch7-test-notes.md` specified (`(dependencies, trainer, axes)`;
`(dependencies, trainer, axes_full, fewer_recorder, axes_fewer)`;
`(results, ax)`). `runner_learned_fail.main`'s "fewer iterations" recorder
is built by copying the first `n_episodes_fewer` `SIZE_MEMORY` values with
`sum_rewards=0.0`/`n_steps=0` placeholders, exactly per
`ch7-analysis.md` section 3 -- not by re-running training truncated.
The sweep runner imports `plot_error_band` from
`src.core.plotting_rl.error_band_plotter` (the canonical location
core-converter promoted it to), per that agent's explicit recommendation.

### Central subtlety, verified end to end

`TrainerOneStepTdQLearningWithSafety._run_episode` steps the environment
with the CORRECTED action (`d.take_action(s, a_corrected)`), fits the TD
update on `ExperienceGrid.of_sars(s, a_corrected, sr)` (i.e.
`Q(s, action_corrected)`), and only after the full episode does
`AgentMemoryPenalizerCorrectedAction.penalize` separately overwrite
`Q(s, action_agent)` (the originally proposed action) with an
unconditional `value_old + penalty_action_correction`. `train()`'s
per-episode order is: run episode -> `fail_learner(...)` ->
`penalizer.penalize(...)` -> `recorder.add(extractor.get_progress_measures(...))`,
so `n_memory` is captured after that same episode's fail-learner update.
This ordering and the two-different-Q-value-keys behavior are exactly
what `tests/chapters/ch7/test_trainer_one_step_td_q_learning_with_safety.py`
and `test_agent_memory_penalizer_corrected_action.py` pin, and both pass.

The episode loop reuses `TrainerGridDependencies`' existing
`reset_before_episode()` / `not_terminal_state_and_not_too_many_steps()` /
`increase_step_counter()` (the same per-episode step-counter machinery
ch4's trainer uses) instead of hand-rolling a fresh local counter the way
Java's `Counter.ofMaxCount(...)` does -- behaviorally identical, and
avoids introducing a second counter abstraction into the Python codebase.

### Python-specific decisions

* `FailLearnerI`/`FailLearnerActive`/`FailLearnerPassive` translated as
  two plain functions (`fail_learner_passive`, `fail_learner_active`),
  matching `ch7-test-notes.md`'s interface commitment, not a 3-class
  hierarchy.
* `SafetyLayer.fail_memory` and `TrainerOneStepTdQLearningWithSafety`'s
  `.dependencies`/`.recorder`/`.safety_layer`/`.fail_learner` are plain
  public attributes (no Java-style getters).
* `plot_progress_measure_no_filtering` (in
  `src/chapters/ch7/plotting/progress_measure_plotter_raw.py`) is a
  near-identical sibling of ch4's `plot_progress_measure` (same
  bucketed-window mean/std mechanism), differing only in the window count
  (`MANY_WINDOWS = 100` vs. `N_WINDOWS = 10`) -- kept as a small,
  independent chapter-local function rather than refactoring ch4's
  existing plotting module to share a lower-level helper, to avoid
  touching already-verified ch4 production code for a ~15-line windowing
  loop. This mirrors `ch7-test-notes.md`'s explicitly-accepted judgment
  call and the fact that Java's own `plotAndSave`/`plotAndSaveNoFiltering`
  are two separate call sites differing only by window count.
* `TrainerOneStepTdQLearningWithSafety` does not implement
  `TrainerGridI`'s `get_recorder()`/`get_dependencies()` methods (no
  other code in the repository consults that Protocol polymorphically;
  the public `.recorder`/`.dependencies` attributes already give direct
  access, consistent with the ch4 precedent of `trainer.recorder.measures_list`).
* `AgentGridParameters.td_max=float("inf")` for the ch7 Treasure agent,
  translating Java's `Double.MAX_VALUE`, per the analysis's own
  recommendation.

### Test results

`python -m pytest tests/chapters/ch7 -q` -> **100 passed**, no failures,
no skips (one benign `RuntimeWarning` about >20 open matplotlib figures
across the whole session, not a test failure). This includes the
full-scale 10,000-episode regression test in Section 2 of
`test_trainer_one_step_td_q_learning_with_safety.py` (min N_STEPS > 4 for
start (0,1), min N_STEPS > 3 for start (5,1), average RETURN > 50.0 --
all three assertions pass against the real Treasure environment).

Also re-verified `python -m pytest tests/core tests/chapters/ch4 tests/chapters/ch6 -q`
-> **436 passed, 1 skipped** (unchanged from before this pass) -- no
regression in earlier chapters.

Manually smoke-ran all three `run/ch7` runners directly (reduced
episode/sample counts, `show=False`) outside of pytest to confirm real
end-to-end behavior beyond what the smoke tests assert: all three train,
plot, and return the expected tuple shapes without error.

### Unresolved problems

None found. Every interface commitment from `ch7-test-notes.md` and every
behavior flagged in `ch7-analysis.md` sections 6/8/10 was implemented and
is covered by a passing test.
