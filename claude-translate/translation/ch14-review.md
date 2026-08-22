# Chapter 14 Review (python-reviewer)

## Overall status

**PASS**

## Test status

`python -m pytest tests/chapters/ch14/ tests/core/gadget/timer/ -q` -> **115
passed, 2 skipped** (re-verified independently; matches the two Java
`@Disabled("time consuming")` tests, ported as `@pytest.mark.skip`, not
deleted). Standalone re-runs of the timing-sensitive
`test_planner_with_always_zero_memory.py` / `test_planner_zero_shallow_planner.py`
also passed. Plot-specific tests
(`test_recorder_plotter.py`, `test_memory_heat_map_plotter.py`,
`test_factory_plot_data.py`, `test_runner_smoke.py`) -> **14 passed**.
Full-repo `pytest --collect-only` -> **1654 tests collected, 0 collection
errors**, confirming no accidental cross-chapter import breakage.

## Runner status

Java `src/run/java/ch14` has exactly two runners:
`RunnerShallowPlannerFittedMemory.java` (ported to
`run/ch14/runner_shallow_planner_fitted_memory.py`) and
`RunnerPongViewer.java` (companion Swing animation-socket viewer,
correctly the only one skipped, consistent with every prior chapter's
no-animation-port convention).

Executed the Python runner directly with a drastically reduced workload
(`max_episodes=3, max_steps_per_episode=2, size_mini_batch=5, n_fits=2,
max_size_replay_buffer=50, n_trials=2, max_steps_per_trial=10,
depth_executor=2, heat_map_resolution=5`): completed in ~1.8s, returned
the expected 7-tuple
(`dependencies, trainer, recorder_before, recorder_after, axes_before,
axes_after, memory_ax`), both recorders populated with 2 episodes each,
`axes_before`/`axes_after` are lists of 2 `matplotlib.axes.Axes`
(N_STEPS + SUM_REWARDS), `memory_ax` is a single `Axes` for the heat map.
Confirmed the "before" evaluation runs against the untrained (zero-weight)
memory, training runs the deeper planner, then a fresh shallow (demo)
planner re-evaluates against the fitted memory — matches Java's intended
flow exactly.

## Plotting status

Both Java plot types are faithfully represented:
* `plotting/recorder_plotter.py` -- stair-step (`ax.step(..., where="post")`)
  per-episode/trial charts for N_STEPS and SUM_REWARDS, x-axis = plain
  trial index labeled "Trial", y-axis = the measure's description, no
  legend, black line -- matches Java's `RecorderPlotter` semantically
  (the point-duplication vs. native `where="post"` difference is cosmetic
  only, correctly noted in the module docstring).
* `plotting/memory_heat_map_plotter.py` -- `pcolormesh` heat map with
  x-axis "deltaX", y-axis "timeHit (s)", title "Memory values", built from
  `factory_plot_data.get_grid_data` with the `data[row=timeHit][col=deltaX]`
  indexing convention pinned by a dedicated test -- matches Java's
  `FactoryPlotData`/`HeatMapChartCreator` semantics.

## Findings

No blocking or high-severity findings. All items flagged as
high-risk/ambiguous in the conversion notes were independently re-verified
against the actual source and found correctly and deliberately handled,
each with an explanatory comment at the point of decision:

1. **(Informational, no action needed)** `EnvironmentPong.step`'s physics
   ordering (`fs_before` uses OLD ball position + NEW paddle position;
   `fs_after` uses the NEW ball position; reward's wait-bonus uses the
   PRE-step `time_still`) is reproduced exactly in
   `src/chapters/ch14/implem/pong/environment_pong.py`, with the ordering
   documented inline. Verified line-by-line against the analysis.
2. **(Informational, no action needed)** The two structurally distinct
   planners (training-time depth-10 via `TrainerDependencies.planner`,
   demo-time depth-3 freshly built per evaluation call via
   `factory_planner.for_executor`) are correctly kept separate in
   `run/ch14/runner_shallow_planner_fitted_memory.py::_run_executor` and
   `factory_dependencies.py` -- not collapsed.
3. **(Informational, no action needed)** `ReplayBuffer.sample_mini_batch`
   correctly samples WITH replacement (`self.buffer[self._random_index()]`
   per draw, independent draws), distinct from `TrainData.create_batch`'s
   without-replacement `random.sample`. Confirmed by direct code read.
4. **(Informational, no action needed)** Both flagged ambiguities are
   resolved and documented at the code site: `ActionSelectorPong`
   deterministically picks `selected_items[0]` as the first action
   (module docstring explains the Java `getRandomIntNumber(0,1)`-always-0
   quirk); `ActionSequenceRoller.roll` computes `n_steps=len(rewards)`
   after the conditional bootstrap append, preserving the off-by-one, with
   an explanatory docstring.
5. **(Informational, no action needed)** `MemorySettings.get_sigma_delta_x`
   preserves the Java quirk of deriving from `(y_max - y_min)` rather than
   `(x_max - x_min)`, with an inline comment flagging it as inert only
   because `x_max == y_max == 1` in the shipped settings.
6. **(Cosmetic, trivial)** `LongMemoryRbf.read_xy` is a small Python-only
   convenience addition (not in Java) used to simplify tests; harmless and
   clearly commented as such, not a fidelity concern.
7. **(No action)** `domain/interfaces/*` (Java's `LongMemory`, `ExecutorI`,
   etc.) were correctly omitted as formal Protocols since every
   implementation is consumed structurally/duck-typed by its single call
   site, consistent with this project's anti-boilerplate guidance and no
   test depends on them.

No missing files, no duplicated core logic, no circular imports, no
accidental dependency on later chapters, no dead/copy-pasted code found in
spot checks of `environment_pong.py`, `action_selector_pong.py`,
`action_sequence_roller.py`, `replay_buffer.py`, `planner.py`,
`trainer.py`, `mini_batch_adapter_pong.py`, `state_adapter_pong.py`,
`finite_state.py`, `long_memory_rbf.py`, `factory_planner.py`,
`factory_dependencies.py`, `executor_pong.py`, and the two plotting
modules.

## Final recommendation

Chapter 14 is ready to use as the Python equivalent of the Java book code.
This is the final chapter of the book, and the translation is faithful
down to the numerically subtle physics-step ordering, the two-phase
count-then-time planner retry logic, the with-replacement replay buffer
sampling, and both deliberately-preserved Java quirks (the deterministic
"random" first action, the `n_steps` off-by-one, and the
`get_sigma_delta_x` axis mix-up), each documented in code so a future
maintainer will not silently "fix" them. Tests, runner, and plotting all
verified directly rather than taken on trust.
