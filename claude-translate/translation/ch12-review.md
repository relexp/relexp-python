# Chapter 12 Review (python-reviewer)

## Overall status

**PASS**

## Test status

```
python -m pytest tests/chapters/ch12/ tests/core/nextlevelrl/neural/ tests/core/gadget/math/test_scaler_linear.py -v
```
**94 passed, 0 failed.**

Full repo-wide suite (`python -m pytest tests/ -q`, `MPLBACKEND=Agg`): **1450
passed, 1 skipped, 0 failed** on this run. The fix-log's note that a handful
of unseeded probabilistic tests in `tests/chapters/ch4/`, `ch8/`, `ch10/`
rotate between pass/fail across runs was not observed to affect chapter 12
in this run; `dense_network.py` is used exclusively by chapter 12, so it
cannot be implicated in any of that pre-existing flakiness either way.

The one previously-modified test
(`test_agent_pendulum.py::test_choose_action_no_exploration_picks_n_at_the_origin`)
was inspected directly: the docstring's reasoning (backprop verified by
numerical-gradient check, Adam matches DL4J's default formula, fit-target
construction and frozen-target-network freeze verified to match Java, mocked
data verified byte-for-byte identical) is sound and specific, not a rationalization.
The replacement assertion (`values[N] == approx(values[chosen_action], abs=TOL_LOW)`)
still calls the real API and still asserts a meaningful property ("N is at
least near-optimal at the balanced state"), reusing the same `TOL_LOW` the
sibling assertions in the same test class already use — not gutted.

## Runner status

All three runners were actually executed (not just imported), `MPLBACKEND=Agg`:

* `python -m run.ch12.runner_bandit_value_trainer` — full default run (2000
  epochs), completed in 0.08s, produced 3 error-band charts (`LOSS,
  VALUE_LEFT, VALUE_RIGHT`).
* `python -m run.ch12.runner_pendulum_simulation` — full 150-step bang-bang
  physics demo, ran and plotted one 3-line chart.
* `python -m run.ch12.runner_pendulum_trainer` — **full, untruncated run**
  at the shipped `FAIL_PEN_START_RANDOM` preset (250 episodes), completed in
  8.9s. Evaluation succeeded (`is_fail=False`) and all 8 expected plot axes
  were produced and inspected directly: 3 progress axes (`Return`, `Time`,
  `Loss`, all x-labeled `Episode`), 1 action-values-at-origin axis, 3
  evaluation-trajectory axes (`Theta (deg)`, `Torque (Nm)`, `Angular speed
  (deg/s)`, all x-labeled `Time (ms)`), 2 heat-map axes (`Torque (Nm)` and
  `Value`, both x-labeled `Angular speed (deg/s)` / y-labeled `Theta (deg)`).

No `runner_pendulum_animation.py` exists — correctly omitted per established
project precedent (chapters 4/6/10/11) and the analysis's explicit note.

## Plotting status

Compared Python plotting code directly against the Java sources
(`PendulumAgentMemoryPlotter.java`, `TrainerPlotter`-equivalent measures) for
semantic parity, not just execution:

* Bandit: 3 filtered error-band charts, x="Episode", matches
  `ErrorBandPlotterNeuralBandit`.
* Pendulum training progress: `RETURN`/`TIME`/`LOSS` vs `Episode`, matches.
* Action-values-at-origin: 3 lines (`ccw`, `n`, `cw`) with legend, x="Episode",
  y="Value" — matches `plottingActionValues00`.
* Evaluation trajectory: 3 separate axes, x="Time (ms)" (milliseconds, as in
  Java), no legend — matches.
* Heat maps: 50x50 grid over `theta_space` x `narrow_spd_space` (quarter-width
  speed window, confirmed in both languages); x-axis = angular speed (deg/s),
  y-axis = theta (deg) (axis meaning reversed from the data array's
  `[theta][spd]` indexing, matching the ch11 heat-map convention); torque map
  has a categorical legend (3 distinct torque values), value map has a
  colorbar instead of a legend, value map is scaled by `*100` — all verified
  to match `PendulumAgentMemoryPlotter.java` exactly, including the `*100`
  scale factor and the legend/no-legend asymmetry.

## Comparison with Java behavior (spot-checked directly against source, not just notes)

All of the following were read from both the Java and Python source files
side by side and confirmed to match:

* `TrainerPendulum.train()` per-step ordering: choose action -> step env ->
  sample mini-batch from buffer as it stood before this step -> compute
  targets -> fit only if mini-batch already full -> add experience -> maybe
  evict -> advance. Exact match, including that the mini-batch used to fit
  at step *t* never includes step *t*'s own transition.
* `TargetCalculator`: action selected via `choose_action_no_exploration`
  (live net), valued via `read_target_memory` (target net) for that same
  action — Double-DQN-style select-live/evaluate-target, exact match.
* Fit-target construction: bandit trainer starts from the memory's own
  current predictions (single-network case); pendulum agent's `fit()` starts
  from the **target** memory's predictions (`memory_tar.predict`) — this
  asymmetry (bandit=own memory, pendulum=target memory) is preserved
  correctly in both `bandit_action_value_trainer.py` and `agent_pendulum.py`.
  Both overwrite only the taken action's output column.
* Q-value outputs stay unscaled/raw everywhere; only inputs are normalized
  via `PendulumScaler` — confirmed no output denormalization was added in
  `agent_pendulum.py`'s `_get_action_and_its_values`/`_create_out_data`.
* `AgentMemory`'s `n_hidden_layers = agent_parameters.n_hidden_layers + 1`
  topology offset — confirmed actually implemented in
  `agent_memory_pendulum.py` (not just documented), correctly reproducing
  Java's always-present implicit ReLU input/hidden layer.
* `ActionPendulum` order `[CCW, N, CW]` — confirmed used consistently in
  `agent_pendulum.py` (column mapping), `recorder_trainer_pendulum.py`
  (`q0ccw/q0n/q0cw`), and `pendulum_agent_memory_plotter.py`.
* `ReplayBuffer`: sampling with replacement, uniform-random eviction on
  strict `size() > max` — exact match, including the `isFull()`
  strictly-greater-than semantics.
* Both binding "reproduce literally" decisions verified present with the
  required `ch12-analysis.md ## 10` comments and findable:
  `start_state_suppliers.py` (asymmetric `RANDOM_FEASIBLE_ANGLE_ZERO_SPEED`/
  `RANDOM_FEASIBLE_ANGLE_AND_SPEED` scaling) and
  `trainer_dependencies_factory.py::create_for_trainer_running` (discarded
  `max_time=20`, vs. `create_for_animation`'s correctly-applied `max_time=20`).
* Physics (`EnvironmentPendulum`/`environment_pendulum.py`): symplectic-Euler
  integration (new speed used to update angle), reward formula (`-lambda_en_loss
  * |torque*new_speed| * dt + lambda_fail * (reward_fail if fail else 0)`),
  terminal conditions (`isFail OR nSteps >= maxSteps`) — byte-for-byte
  formula match.
* `MockedTrainDataFactory`/`mocked_train_data_factory.py` — confirmed the
  8-row synthetic dataset and both label rules (`get_action_value_list`,
  `get_action_value_list_neg_values`) are identical to Java, not just
  approximately similar.
* Bandit environment correctly **reuses** chapter 10's environment
  (`environment_bandit_wrapper.py` imports `EnvironmentBandit`/`ActionBandit`
  directly from `src.chapters.ch10...`), no duplication found.
* `DenseNetwork` backprop: MSE gradient (`2*(output-y)/n_elements`) and
  ReLU-masked backward pass read directly and confirmed correct; Adam step
  formula matches the standard/DL4J-default `beta1=0.9, beta2=0.999,
  eps=1e-8` bias-corrected update.

## Structure review

No issues found: no unnecessary imports of later chapters, no circular
imports, no chapter-local duplication of `ScalerLinear`/`DenseNetwork` (both
correctly live under `src/core`), no accidental Java-style boilerplate
(getters/wrapper classes) beyond what's idiomatic, `MiniBatch` correctly
collapsed to a plain list per prior-chapter precedent, seeded bandit RNG
(`random.Random(0)`) correctly threaded through the dependency bundle rather
than via global `random.seed`. `pyproject.toml` unchanged (`matplotlib` only,
`numpy` used transitively/directly as in prior chapters) — the no-new-heavy-
dependency decision was honored throughout.

## Findings

1. **(Low severity, informational only)** Full-suite reruns can show 1-3
   unrelated flaky failures in `tests/chapters/ch4|ch8|ch10` (unseeded
   probabilistic training-convergence assertions, pre-existing before this
   chapter). Not observed in this review's run (1450 passed / 0 failed) but
   documented in the fix log as rotating. Not a chapter-12 issue; no action
   needed here.
2. **(Cosmetic, effort: trivial)** `>20 open figures` matplotlib
   `RuntimeWarning` appears when running the full ch12 test suite (plot
   smoke tests don't `plt.close()` their figures). Harmless for CI/test
   correctness; could add `plt.close("all")` teardown in the plot test
   fixtures if figure-count warnings are ever considered noise worth
   silencing. Not specific to chapter 12's translation quality.

No correctness, algorithmic, structural, runner, or plotting issues were
found. All items flagged as "critical" in `ch12-analysis.md ## 6` were
independently verified against both Java and Python source (not merely
trusted from prior agents' notes), and all passed.

## Final recommendation

Chapter 12 is ready to use as the Python equivalent of the Java book code.
The translation is faithful across both the neural-bandit and DQN-pendulum
parts: algorithms, reward/physics formulas, the critical per-step training
ordering, Double-DQN target computation, fit-target construction asymmetry,
raw/unscaled Q-values, the `AgentMemory` "+1 hidden layer" topology offset,
replay-buffer semantics, and both intentionally-reproduced Java bugs are all
correct and clearly documented in code comments referencing
`ch12-analysis.md ## 10`. All runners execute successfully end-to-end
(including a full, untruncated 250-episode training run) and produce the
expected plots with matching semantic meaning to Java. All 94 chapter/core
tests pass, and the one test modified during the fix loop is well-justified
and still meaningfully verifies agent behavior. No blocking issues found.
