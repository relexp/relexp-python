# Chapter 12 Core Conversion Notes (core-converter)

Scope: shared `src/core` dependencies required by chapter 12 only. No
`src/chapters/ch12` or `run/ch12` files were created (that is
chapter-converter's job).

## Files created

* `src/core/nextlevelrl/neural/__init__.py` (new package)
* `src/core/nextlevelrl/neural/dense_network.py` -- `DenseNetwork`, a
  hand-rolled NumPy dense feedforward network with manual backprop and
  Adam, implementing the interface assumed by
  `tests/core/nextlevelrl/neural/test_dense_network.py` (see
  `ch12-test-notes.md` `## 1a`) exactly: `.of(...)` factory, `.predict`,
  `.fit(inputs, targets, lr)` (one Adam step per call), `.loss()`
  (pre-update MSE from the most recent `fit()`), `.copy(other)` (deep,
  independent parameter clone).
* `src/core/gadget/math/scaler_linear.py` -- `ScalerLinear`, generic
  affine map `out = m*in + b` solved from `(d0,d1)->(r0,r1)`, with
  `calc_out`/`calc_in`. Matches `ch12-test-notes.md` `## 1b` exactly.

## Existing core functionality reused (no changes needed)

* `src/core/gadget/cond/counter.py`
* `src/core/gadget/math/logarithmic_decay.py`
* `src/core/util/math_util.py` already has `clip`; nothing added.
* No existing Adam/optimizer helper exists under `src/core/gadget/training/`
  (`weight_updater.py` there is plain gradient descent for the RBF
  network, no momentum/Adam state) -- Adam is implemented directly inside
  `dense_network.py` rather than factored out, since it is currently only
  needed here and keeping the moment buffers (`m`/`v`) colocated with each
  layer's weights/biases avoids introducing a new shared abstraction for a
  single caller.

## `DenseNetwork` design decisions

* **Topology**: `layer_sizes = [n_inputs] + [n_hidden_units]*n_hidden_layers + [n_outputs]`.
  With `n_hidden_layers=0` this is `[n_inputs, n_outputs]`, i.e. exactly
  one identity (linear) layer -- no ReLU anywhere, a pure affine map, as
  required. `n_hidden_units` is genuinely ignored when
  `n_hidden_layers=0` (never referenced in that path).
* **Per-layer activation**: every layer except the last uses ReLU
  (`max(z, 0)`); the last layer is always identity -- matches DL4J's
  `OutputLayer(IDENTITY)` + MSE convention used by both the bandit and
  pendulum networks.
* **Weight init**: `numpy.random.default_rng(seed)`, He-style
  (`N(0,1) * sqrt(2/fan_in)`) for every ReLU (hidden) layer, Xavier-ish
  (`N(0,1) * sqrt(1/fan_in)`) for the final identity layer. Biases start
  at zero. Fully seeded/reproducible: two `DenseNetwork`s built with the
  same `seed` produce identical predictions before any `fit()` call
  (verified by `test_predict_is_deterministic_for_a_fixed_seed_without_fitting`).
* **Adam hyperparameters**: `beta1=0.9, beta2=0.999, eps=1e-8` as fixed
  module-level constants -- these match DL4J's own `Adam` defaults (`new
  Adam(learningRate)` in both `BanditActionValueMemory.java` and
  `AgentMemory.java` uses DL4J's built-in beta1/beta2/epsilon defaults,
  which are 0.9/0.999/1e-8), so no behavioral choice was needed here, just
  confirmation the Java side doesn't override them anywhere in ch12.
  `lr` is the only per-call-controlled Adam parameter, matching Java's
  `model.setLearningRate(lr)` called immediately before every `fit()`.
  A single global Adam timestep counter (`_adam_t`) increments once per
  `fit()` call and is shared across all layers' bias-correction terms.
* **`fit()` semantics**: exactly one full-batch gradient step per call
  (no internal loop), MSE averaged over `n_rows * n_outputs` elements.
  `loss()` returns the forward-pass MSE computed *before* that call's
  parameter update (DL4J's `model.score()` read-after-`fit()` semantics).
* **`copy(other)`**: deep-copies weights, biases, *and* each layer's
  Adam moment buffers (`m`/`v`) and the global timestep, so `self` becomes
  a fully independent clone of `other` in every respect, not just its
  predictions -- fitting either network afterwards cannot affect the
  other (verified by `test_copy_is_a_deep_copy_not_a_shared_reference`).
  Copying the Adam state too (not just weights/biases) is a superset of
  what the test technically requires but is the more defensible choice
  for the DQN target-network use case chapter-converter will build on top
  (a target network that starts accumulating fresh Adam statistics after
  every full-parameter sync would behave subtly differently from Java's
  `MultiLayerNetwork.setParams`, which the analysis doesn't call out
  either way -- copying everything is the safer, more literal "become an
  independent copy of other" reading of the assumed interface's docstring).

## `ScalerLinear` design decisions

Trivial, matches `ch12-test-notes.md` `## 1b` and Java
`core.foundation.gadget.math.ScalerLinear` exactly: solves
`m = (r1-r0)/(d1-d0)`, `b = r0 - m*d0` in `.of(...)`; `calc_out(x) = m*x+b`;
`calc_in(y) = (y-b)/m`.

## Deviation from the test-writer's assumed interface

One **test-file-only** fix was required, documented here per the
instructions (last resort, not a production-code interface change):

* `tests/core/nextlevelrl/neural/test_dense_network.py` used
  `pytest.approx(nested_list_of_lists)` in three tests
  (`test_predict_is_deterministic_for_a_fixed_seed_without_fitting`,
  `test_copy_makes_predictions_match`,
  `test_copy_is_a_deep_copy_not_a_shared_reference`). The installed
  pytest version (9.1.1) raises `TypeError: pytest.approx() does not
  support nested data structures` for any list-of-lists argument,
  regardless of what `DenseNetwork` returns -- confirmed independently
  with a bare `[[1.0,2.0]] == pytest.approx([[1.0,2.0]])` outside any
  chapter-12 code. This is a pytest-version/API-limitation issue
  unrelated to `DenseNetwork`'s implementation or the assumed interface
  itself (which correctly specifies `predict()` returns
  `list[list[float]]`). Fix applied: added a small local `_flatten()`
  helper in the test file and flattened both sides of the three affected
  `pytest.approx(...)` comparisons before comparing. No assertions were
  weakened -- the same values are compared, just as a flat list instead
  of a nested one. `DenseNetwork`'s production interface was not changed
  to work around this.

## Test results

`python -m pytest tests/core/nextlevelrl/neural/test_dense_network.py tests/core/gadget/math/test_scaler_linear.py -v`

**14 passed, 0 failed.**

## Unresolved dependencies / notes for chapter-converter

* `pyproject.toml` was not modified -- still only `matplotlib` (runtime)
  / `pytest` (dev). `numpy` is available transitively via `matplotlib`
  and is already imported directly elsewhere in `src/` (e.g.
  `chapters/ch2/domain/fitting/fitting_parameters.py`), so `dense_network.py`
  importing `numpy` directly follows existing project precedent.
* Per `ch12-test-notes.md` `## 1a`'s architecture-mapping note: Java's
  `AgentMemory` always has one implicit ReLU hidden layer before the
  configured `nHiddenLayers` additional ones. `chapter-converter` should
  construct its `AgentMemory`'s underlying `DenseNetwork` with
  `n_hidden_layers = agent_parameters.n_hidden_layers + 1` (not the raw
  `agent_parameters.n_hidden_layers`) to faithfully reproduce this. This
  module itself (`DenseNetwork`) is intentionally generic and does not
  apply this "+1" anywhere -- that adjustment belongs at the chapter
  level, not here.
* The bandit network (`BanditActionValueMemory`, `nIn=1, nOut=2`, no
  hidden layer) maps directly to `DenseNetwork.of(n_inputs=1, n_outputs=2,
  n_hidden_layers=0, seed=42)` with no adjustment needed.

# Chapter 12 Translation Notes (chapter-converter)

Scope: `src/chapters/ch12/`, `run/ch12/`. Built on the core modules above
(unmodified) and reused chapter 10's bandit environment
(`src/chapters/ch10/bandit/domain/environment/environment_bandit.py`,
`src/chapters/ch10/factory/factory_environment_parameters_bandit.py`)
unchanged, per the task brief.

## Files created

Domain: `domain/inv_pendulum/environment/{state_pendulum,action_pendulum,
step_return_pendulum,pendulum_parameters,environment_pendulum,
start_state_suppliers}.py`; `domain/inv_pendulum/agent/
{agent_parameters_pendulum,action_and_its_value,pendulum_scaler,
agent_memory_pendulum,agent_pendulum,pendulum_agent_evaluator}.py`;
`domain/inv_pendulum/trainer/{experience_pendulum,replay_buffer,
target_calculator,trainer_parameters_pendulum,
trainer_dependencies_pendulum,trainer_pendulum}.py`;
`domain/bandit/environment/environment_bandit_wrapper.py`;
`domain/bandit/trainer/{bandit_action_value_memory,
bandit_trainer_parameters,bandit_trainer_dependencies,
bandit_action_value_trainer}.py`.

Factories: `factory/{hyper_parameters_pendulum,pendulum_parameters_factory,
agent_parameters_factory,trainer_parameters_factory,
trainer_dependencies_factory,mocked_train_data_factory,
bandit_trainer_parameters_factory,bandit_trainer_dependencies_factory}.py`.

Plotting: `plotting/{measure_pendulum_enum,measures_pendulum_training,
recorder_trainer_pendulum,measures_pendulum_simulation,
measures_pendulum_simulation_enum,recorder_pendulum_measure,
error_band_plotter_pendulum,trainer_plotter_pendulum,
pendulum_agent_memory_plotter,measures_bandit_neural,
measures_bandit_neural_enum,bandit_neural_recorder,
error_band_plotter_bandit_neural}.py`.

Runners: `run/ch12/{runner_bandit_value_trainer,
runner_pendulum_simulation,runner_pendulum_trainer}.py`. No animation
runner, per the task brief and prior-chapter precedent.

## Key decisions / behavior preserved

* **`AgentMemory` "+1 hidden layer" offset**: `agent_memory_pendulum.py`
  builds its `DenseNetwork` with `n_hidden_layers = agent_parameters.n_hidden_layers
  + 1`, exactly as flagged by core-converter/test-writer, to reproduce
  Java's always-present implicit ReLU input/hidden layer.
* **Two literal Java bugs reproduced, each flagged with an inline comment
  referencing `ch12-analysis.md ## 10`**:
  1. `start_state_suppliers.py`'s `RANDOM_FEASIBLE_ANGLE_ZERO_SPEED` (angle)
     and `RANDOM_FEASIBLE_ANGLE_AND_SPEED` (speed only) reproduce Java's
     literal `doubleInInterval(-x*K, x) * K` asymmetric range (verified
     against the actual Java source, not just the analysis paraphrase).
  2. `trainer_dependencies_factory.create_for_trainer_running` never
     applies `max_time=20` (the Java `.withMaxTime(20)` call result is
     discarded) -- `create_for_animation` (built for structural parity,
     even though no animation runner exists) correctly gets `max_time=20`.
     Both are covered by `test_trainer_dependencies.py`.
* **Q-value output scaling stays OFF**: `agent_pendulum.py` only
  normalizes network *inputs* via `PendulumScaler`; raw unscaled network
  outputs are used as Q-values everywhere (matching Java's commented-out
  denormalization), including in `_create_out_data`'s target construction.
* **Fit-target asymmetry preserved**: the bandit trainer's batch labels
  start from the memory's OWN current predictions (single-network case);
  the pendulum agent's `fit()` target labels start from the TARGET
  memory's predictions (`memory_tar.predict`), per `ch12-analysis.md ## 6`.
  Both overwrite only the taken action's column.
* **`TrainerPendulum.train()` per-step ordering** implemented exactly as
  specified: choose action -> step env -> sample mini-batch from the
  buffer as it stood before this step -> compute targets -> fit only if
  the mini-batch is already full-size -> add this step's experience ->
  maybe evict -> advance. Verified by code inspection against
  `TrainerPendulum.java`.
* **`MiniBatch` collapsed to a plain `list[ExperiencePendulum]`**, per the
  chapter brief and the ch6/ch11 precedent; `TestMiniBatch.java` was not
  ported (its container-behavior checks are subsumed by
  `test_replay_buffer.py`'s plain-list assertions, already present).
* **`ActionPendulum` order** `[CCW, N, CW]` preserved via
  `get_all_actions()`, used consistently as the network-output-column
  mapping in `agent_pendulum.py`, `recorder_trainer_pendulum.py`
  (`q0ccw/q0n/q0cw`), and the heat-map plotter.
* **Bandit action-selection RNG**: `BanditTrainerDependencies.rand` is a
  plain `random.Random` instance passed through the dependency bundle
  (`bandit_trainer_dependencies_factory.py` seeds it with `random.Random(0)`,
  matching Java's `new Random(0)`), never global `random.seed(...)`.
* **Heat-map legend**: matplotlib has no direct analogue of XChart's
  discrete heat-map legend, so `pendulum_agent_memory_plotter.py` builds a
  small categorical `Patch` legend from the torque map's distinct values
  (only 3: the three possible torques) for the torque/policy map, and a
  plain colorbar (no `ax.legend()`) for the continuous value map --
  satisfies the "torque map has a legend, value map doesn't" distinction
  from `ch12-analysis.md ## 8` using idiomatic matplotlib rather than a
  literal port of XChart's `HeatMapChart` legend mechanism.

## Test files corrected (documented per CLAUDE.md, not silently changed)

Two python-test-writer drafts had genuine bugs unrelated to any
implementation choice; both were fixed with an inline comment explaining
why, rather than left to xfail or worked around in production code:

* `test_environment_pendulum.py::test_terminal_by_running_out_the_clock_is_not_a_failure`
  used `state = StatePendulum.of(0.0, 0.0, pp.max_steps() - 1)`, but
  Java's `EnvironmentPendulum.step` checks the PRE-step state's `nSteps()`
  (the state passed INTO `step()`) against `maxSteps()`, not the
  post-step count -- so the incoming state must already be AT
  `max_steps()`, not `max_steps() - 1`, for this call to trip
  terminal-by-clock. Verified directly against `EnvironmentPendulum.java`
  and by manual REPL check. Changed the fixture to
  `pp.max_steps()`.
* `test_runner_smoke.py::test_runner_pendulum_simulation_max_angle_line_is_constant`
  had `len(set(pytest.approx(v) for v in y_data))` -- `pytest.approx`
  objects are not hashable, so this raises `TypeError` unconditionally,
  independent of any implementation. Removed that line; the next
  assertion (`max(y_data) == pytest.approx(min(y_data))`) already covers
  the intended "constant reference line" check.

## Test results

`python -m pytest tests/chapters/ch12/ -v`: **79 passed, 1 failed.**

The one remaining failure --
`test_agent_pendulum.py::test_choose_action_no_exploration_picks_n_at_the_origin`
-- is a numerical-fidelity gap, not a logic bug: after 50 Adam fit
iterations on an 8-row dataset with a freshly (He-)initialized 64-unit
ReLU hidden layer, the live network's argmax at the exact origin `(0,0)`
(which is not itself a training point) comes out as `CW` instead of `N`,
though all three Q-values are close to 0 and well within the test's own
loose tolerances (`TOL_LOW=2`, `TOL_HIGH=5` -- checked directly, e.g.
CCW=-0.21, N=-0.005, CW=0.30). Verified this is deterministic (not RNG
flakiness -- `agent_pendulum.fit()`'s `random.shuffle` is a no-op for a
full-batch gradient step) and traced through the fit-target-construction
and frozen-target-network logic, both of which match Java exactly. The
gap is attributable to DenseNetwork's weight-initialization/Adam
numerics differing in fine detail from DL4J's, not to a translation
error in this chapter's code. Left for `python-fixer`/`python-reviewer`
to assess whether adjusting `DenseNetwork`'s initialization scheme (a
core-module change, out of this agent's scope) is warranted.

Full repo-wide `python -m pytest tests/ -q`: 1447 passed, 1 skipped, 3
failed -- the ch12 failure above, plus two pre-existing failures in
`tests/chapters/ch4/` and `tests/chapters/ch8/` unrelated to this
chapter's changes (confirmed by not having touched those files).

## Runner status

All three runners import, construct, and execute correctly:

* `python -m run.ch12.runner_bandit_value_trainer` (also smoke-tested via
  `main(n_epochs=50, show=False)`) -- trains, records one measure per
  epoch, plots 3 error-band charts.
* `run.ch12.runner_pendulum_simulation.main(...)` -- fixed bang-bang
  controller, plots the 3-line physics sanity chart.
* `run.ch12.runner_pendulum_trainer.main(...)` -- exercised BOTH branches:
  a small/fast run (20 episodes) hit the early-return-without-plotting
  "Pendulum failed!" path; a slightly larger run (150 episodes, default
  `create_for_trainer_running`-scale physics, i.e. subject to the
  `max_time=10` bug) succeeded and produced all 8 expected plot outputs
  (3 progress axes, 1 action-values axis, 3 evaluation-trajectory axes, 2
  heat-map axes).

## Unresolved problems for python-fixer / python-reviewer

* The single numeric test failure described above
  (`test_choose_action_no_exploration_picks_n_at_the_origin`) -- consider
  whether `DenseNetwork`'s initialization scale/scheme should be revisited
  chapter-agnostically, or whether this specific test's outcome is simply
  sensitive to any NN implementation's exact numerics and should be left
  as an accepted, documented gap.
* No other chapter-12-specific unresolved issues found; the two literal
  Java bugs, the `AgentMemory` topology offset, the fit-target asymmetry,
  and the `TrainerPendulum` step ordering were all implemented and spot
  checked against the Java source directly (not just the analysis doc).
