# Chapter 12 Test Notes (python-test-writer)

Tests only. No production code (`src/`, `run/`) was created or modified.
Every new test file below is expected to fail/error on collection until
`core-converter` and `chapter-converter` have run -- that is expected and
correct for this stage of the pipeline.

## 1. New core module -- exact assumed interface for `core-converter`

This is the single most important thing for the next agent to align to.

### 1a. `src/core/nextlevelrl/neural/dense_network.py` -- `DenseNetwork`

Hand-rolled NumPy dense feedforward network, manual backprop, Adam
optimizer. No torch/tensorflow/sklearn. Mirrors the style of the existing
`src/core/nextlevelrl/radial_basis/rbf_network.py`.

```python
@dataclass
class DenseNetwork:
    n_inputs: int
    n_outputs: int
    n_hidden_layers: int = 0     # 0 = pure affine input->output, NO ReLU anywhere
    n_hidden_units: int = 0      # width of EVERY hidden layer; ignored if n_hidden_layers == 0
    seed: int | None = None      # controls weight/bias initialization only

    @staticmethod
    def of(n_inputs: int, n_outputs: int, n_hidden_layers: int = 0,
           n_hidden_units: int = 0, seed: int | None = None) -> "DenseNetwork": ...

    def predict(self, inputs: list[list[float]]) -> list[list[float]]: ...
        # Batch forward pass. Hidden layers (if any) use ReLU; output
        # layer is ALWAYS identity/linear (matches DL4J's
        # OutputLayer(IDENTITY) + MSE convention used by BOTH the bandit
        # and pendulum networks in this chapter).

    def fit(self, inputs: list[list[float]], targets: list[list[float]], lr: float) -> None: ...
        # EXACTLY one Adam gradient step over the full batch given
        # (matches DL4J's one-fit()-call == one-epoch default; NO
        # internal mini-batching or multi-epoch looping). MSE loss,
        # averaged over rows and output dims. Adam beta1/beta2/eps use
        # fixed internal defaults (0.9/0.999/1e-8); only `lr` is
        # caller-controlled per call (matches Java's
        # model.setLearningRate(lr) called fresh before every fit()).

    def loss(self) -> float: ...
        # MSE loss computed during the most recently completed fit()
        # call (the PRE-update forward pass -- matches DL4J's
        # model.score() semantics read right after fit()).

    def copy(self, other: "DenseNetwork") -> None: ...
        # In place: self's parameters become an INDEPENDENT copy of
        # other's parameters (self <- other, matching Java's
        # `target.copy(live)` == "target becomes a copy of live"
        # convention, used identically by AgentMemory.copy /
        # RbfNetwork.copy_weights). After copy(), fitting either network
        # must NOT affect the other.
```

Tested generically (independent of chapter 12) in
`tests/core/nextlevelrl/neural/test_dense_network.py`: output shape,
determinism for a fixed seed, `n_hidden_layers=0` behaves as a pure
affine/linear map (no ReLU) and fits known linear data, backprop reduces
loss over iterations (XOR, since it needs a hidden layer to be
learnable), `fit()` is a single step (not an internal convergence loop),
and `copy()` produces an independent-but-identical clone.

**IMPORTANT architecture-mapping note for chapter-converter** (not
core-converter's concern, but flagged here since it affects how
`AgentMemory` should be built on top of `DenseNetwork`): Java's
`AgentMemory` ALWAYS constructs one initial `Dense(nIn=nInputs,
nOut=nHiddenUnits, ReLU)` layer, THEN `nHiddenLayers` additional
`Dense(nHiddenUnits, nHiddenUnits, ReLU)` layers, then the output layer --
i.e. even the shipped `nHiddenLayers=0` configuration ALWAYS has ONE
ReLU hidden layer of width `nHiddenUnits` in Java, it is never a pure
linear map. This is different from `DenseNetwork`'s own `n_hidden_layers=0`
meaning ("no hidden layer at all", tested directly above). To faithfully
reproduce Java's `AgentMemory` topology, `chapter-converter` most likely
needs to construct its underlying `DenseNetwork` with
`n_hidden_layers = agent_parameters.n_hidden_layers + 1` (and
`n_hidden_units = agent_parameters.n_hidden_units`), NOT
`n_hidden_layers = agent_parameters.n_hidden_layers` directly. The
chapter-level tests in this repo (`test_agent_pendulum.py` /
`test_agent_memory_fitting.py`) do not hard-code an assumption either way
-- they only assert loose-tolerance input/output shape behavior, which a
correct implementation satisfies regardless of this off-by-one -- but a
python-reviewer pass should specifically check this mapping, since
getting it wrong changes the shipped agent's actual expressive power
(linear vs. one-ReLU-hidden-layer) without any existing test catching it.

### 1b. `src/core/gadget/math/scaler_linear.py` -- `ScalerLinear`

```python
@dataclass
class ScalerLinear:
    m: float
    b: float

    @staticmethod
    def of(d0: float, d1: float, r0: float, r1: float) -> "ScalerLinear": ...
        # Solves m, b such that calc_out(d0) == r0 and calc_out(d1) == r1.

    def calc_out(self, x: float) -> float: ...  # out = m*x + b
    def calc_in(self, y: float) -> float: ...   # inverse: in = (y - b) / m
```

Generic, reusable (matches Java `core.foundation.gadget.math.ScalerLinear`
living in the shared core package, not chapter-local). Tested in
`tests/core/gadget/math/test_scaler_linear.py`. Chapter 12's
`PendulumScaler` wraps two `ScalerLinear` instances (angle, angular
speed) -- tested indirectly via `tests/chapters/ch12/test_pendulum_scaler.py`.

## 2. Java tests translated

| Java test | Python file | Notes |
|---|---|---|
| `TestEnvironmentPendulum` | `test_environment_pendulum.py` | + 1 new test: running out the clock is NOT a failure |
| `TestAgentPendulum` | `test_agent_pendulum.py` | loose tolerances preserved (TOL_LOW=2, TOL_HIGH=5) |
| `TestAgentMemoryFitting` | `test_agent_memory_fitting.py` | kept as a SEPARATE file (lower-level `AgentMemory`, TOL=2, N_ITER=200) |
| `TestMiniBatch` | -- NOT ported -- | `MiniBatch` collapsed to a plain `list[ExperiencePendulum]` (ch12-analysis.md sections 7/9/10, same simplification already applied to `MultiStepResults` in ch6/ch11); its size/contains/iteration checks are subsumed by `test_replay_buffer.py`'s plain-list assertions |
| `TestReplayBuffer` | `test_replay_buffer.py` | + 1 new test: buffer reaches exactly `max_size` without eviction (strict `>` semantics) |
| `TestPendulumScaler` | `test_pendulum_scaler.py` | + 2 new boundary-mapping tests |
| `TestStartStateSupplierEnum` | `test_start_state_supplier_enum.py` | TIGHTENED per the analysis's own note -- see section 3 below |
| `TestStatePendulum` | `test_state_pendulum.py` | uses `angle=`-style label, not Java's `nOccupied` typo, per instructions |
| `TestTargetCalculator` | `test_target_calculator.py` | ported 1:1 (TOL=10) + 1 new isolated Double-DQN test, see section 4 |
| `TestTrainer` (`@Disabled` in Java) | `test_trainer_pendulum.py` | NOT a literal port -- see section 5 |
| `TestTrainerDependencies` | `test_trainer_dependencies.py` | + the `maxTime` bug-reproduction tests, see section 3 |

## 3. Two literal Java bugs, reproduced (not fixed)

* **`StartStateSupplierEnum` asymmetric-scaling bug**
  (`test_start_state_supplier_enum.py`): `RANDOM_FEASIBLE_ANGLE_ZERO_SPEED`'s
  angle and `RANDOM_FEASIBLE_ANGLE_AND_SPEED`'s speed are asserted against
  the literal buggy range `[-max*K*K, max*K]` (K_ANGLE=0.1, K_SPD=0.2),
  not the evidently-intended symmetric `[-max*K, max*K]`. Every assertion
  is commented with "KNOWN JAVA BUG, reproduced literally". This is a
  genuine strengthening over the original Java test, which only checked
  `abs(angle) < angleMax` and would not have caught the bug at all.
* **`TrainerDependenciesFactory.create_for_trainer_running`'s discarded
  `withMaxTime(20)`** (`test_trainer_dependencies.py`): asserts
  `max_time == 10` (not 20) for `create_for_trainer_running`, and
  `max_time == 20` for `create_for_animation` (bug-free path), directly
  contrasting the two.

## 4. New tests added (no Java coverage existed)

* `tests/core/nextlevelrl/neural/test_dense_network.py` -- generic NN core
  module tests (backprop reduces loss, 0-hidden-layer == linear
  regression, hidden layer fits XOR, `fit()` is a single step, `copy()`
  independence). No Java equivalent (DL4J is a library).
* `tests/core/gadget/math/test_scaler_linear.py` -- generic affine-scaler
  tests. No Java equivalent (Java has no test for `ScalerLinear` either).
* `test_target_calculator.py::test_double_dqn_selects_with_live_net_but_evaluates_with_target_net`
  -- isolates the Double-DQN select-live/evaluate-target formula by
  deliberately diverging the live and target nets (only live is fit) and
  checking the exact formula
  `reward + discount_factor * find_action_value(live_best, read_target_memory(state_new))`,
  without depending on the two nets' argmax agreeing. Flagged in
  ch12-analysis.md section 7 as missing Java coverage.
* `test_trainer_pendulum.py` -- small end-to-end `TrainerPendulum.train()`
  smoke test (`createForTrainerTest()`-scale, `n_episodes=100`). NOT a
  literal port of the `@Disabled` Java test: uses a LOOSER, more robust
  directional assertion (last-quarter mean episode length >= 80% of
  first-quarter mean) instead of the disabled test's `max(nSteps) >
  0.9*maxSteps`, since the Java test was most likely disabled for
  flakiness/runtime, not incorrectness. **Flag for python-fixer**: if
  even this looser assertion proves flaky against the real
  implementation, prefer tuning episode count/threshold over deleting or
  vacuously weakening the test (per CLAUDE.md).
* `tests/chapters/ch12/test_bandit_trainer.py` -- entirely new: covers
  `BanditActionValueMemory` (predict shape, "only update the taken
  action's Q-value" fit rule), `EnvironmentBanditWrapper` (reward
  plausibility, reused ch10 environment), `BanditTrainerDependencies`
  (seeded `get_action_zero_or_one()` determinism for a fixed
  `random.Random(0)` -- Python-vs-Python determinism only, NOT
  Java-vs-Python sequence matching, per ch12-analysis.md section 10), and
  `BanditActionValueTrainer.train()` (records one measure per epoch,
  learns to prefer the higher-paying action). Zero Java coverage existed
  for any of these (ch12-analysis.md section 7).
* Plot smoke tests, all new (Java has no plot tests anywhere in this
  chapter): `test_error_band_plotter_bandit_neural.py`,
  `test_trainer_plotter_pendulum.py` (progress curves, the
  action-values-at-(0,0) 3-line chart with legend, the 3 no-legend
  evaluation-trajectory charts in milliseconds), and
  `test_pendulum_agent_memory_plotter.py` (both heat maps, including the
  narrow-quarter-width speed range and the torque-map-has-legend /
  value-map-has-no-legend asymmetry).
* `tests/chapters/ch12/test_runner_smoke.py` -- new for all 3
  non-animation runners, following ch10/ch11 precedent. Notably,
  `runner_pendulum_trainer`'s assumed `main()` mirrors Java's
  early-return-without-plotting when evaluation fails (returns `None`
  axes in that branch) -- the test tolerates either outcome rather than
  assuming training always succeeds within a small smoke-test budget.

## 5. Assumed chapter-12 module paths (for chapter-converter)

Every test file's own docstring documents its specific assumed
interface in detail; this is a flat index for convenience. All under
`src/chapters/ch12/` unless noted, `snake_case`, no getters/wrapper
classes per CLAUDE.md.

```
domain/inv_pendulum/environment/state_pendulum.py         StatePendulum
domain/inv_pendulum/environment/pendulum_parameters.py    PendulumParameters
domain/inv_pendulum/environment/action_pendulum.py        ActionPendulum (Enum)
domain/inv_pendulum/environment/step_return_pendulum.py   StepReturnPendulum
domain/inv_pendulum/environment/environment_pendulum.py   EnvironmentPendulum
domain/inv_pendulum/environment/start_state_suppliers.py  StartStateSupplierEnum

domain/inv_pendulum/agent/agent_parameters_pendulum.py    AgentParameters
domain/inv_pendulum/agent/action_and_its_value.py         ActionAndItsValue, find_action_value()
domain/inv_pendulum/agent/pendulum_scaler.py               PendulumScaler
domain/inv_pendulum/agent/agent_memory_pendulum.py         AgentMemory
domain/inv_pendulum/agent/agent_pendulum.py                AgentPendulum
domain/inv_pendulum/agent/pendulum_agent_evaluator.py      PendulumAgentEvaluator

domain/inv_pendulum/trainer/experience_pendulum.py         ExperiencePendulum
domain/inv_pendulum/trainer/replay_buffer.py                ReplayBuffer (sample_mini_batch -> plain list)
domain/inv_pendulum/trainer/target_calculator.py            TargetCalculator
domain/inv_pendulum/trainer/trainer_parameters_pendulum.py  TrainerParameters
domain/inv_pendulum/trainer/trainer_dependencies_pendulum.py TrainerDependencies
domain/inv_pendulum/trainer/trainer_pendulum.py             TrainerPendulum (exposes .dependencies, .recorder)

domain/bandit/environment/environment_bandit_wrapper.py    EnvironmentBanditWrapper
domain/bandit/trainer/bandit_action_value_memory.py        BanditActionValueMemory
domain/bandit/trainer/bandit_trainer_parameters.py         BanditTrainerParameters
domain/bandit/trainer/bandit_trainer_dependencies.py       BanditTrainerDependencies
domain/bandit/trainer/bandit_action_value_trainer.py       BanditActionValueTrainer

factory/pendulum_parameters_factory.py     create_for_test/create_for_trainer_test/
                                            create_for_trainer_running_fail_penalty/
                                            create_for_trainer_running_closer_to_ref_reward
factory/agent_parameters_factory.py        create_for_test/create_for_trainer_test/create_for_trainer_running
factory/trainer_parameters_factory.py      create_for_test/create_for_trainer_test/create_for_trainer_running
factory/trainer_dependencies_factory.py    create_for_test/create_for_trainer_test/
                                            create_for_trainer_running/create_for_animation
factory/hyper_parameters_pendulum.py       HyperParametersPendulum + FAIL_PEN_START_UPRIGHT/
                                            CLOSE_TO_REF_START_UPRIGHT/FAIL_PEN_START_RANDOM
factory/mocked_train_data_factory.py       get_list_of_inputs/get_action_value_list/
                                            get_action_value_list_neg_values/get_list_of_random_inputs/
                                            get_action_value_list_with_value
factory/bandit_trainer_parameters_factory.py  produce()
factory/bandit_trainer_dependencies_factory.py produce(env_params, trainer_params)

plotting/measures_bandit_neural.py + measures_bandit_neural_enum.py
plotting/bandit_neural_recorder.py
plotting/error_band_plotter_bandit_neural.py
plotting/measures_pendulum_training.py + measure_pendulum_enum.py
plotting/recorder_trainer_pendulum.py
plotting/measures_pendulum_simulation.py + measures_pendulum_simulation_enum.py
plotting/recorder_pendulum_measure.py
plotting/error_band_plotter_pendulum.py
plotting/trainer_plotter_pendulum.py       plot_train_evolution/plot_action_values_at_origin/
                                            plot_evaluation_trajectory
plotting/pendulum_agent_memory_plotter.py  compute_grid_data/plot_heat_maps

run/ch12/runner_bandit_value_trainer.py    main(n_epochs=..., learning_rate=..., batch_size=..., show=...)
run/ch12/runner_pendulum_simulation.py     main(n_steps=..., n_steps_between_recording=..., show=...)
run/ch12/runner_pendulum_trainer.py        main(n_episodes=..., time_max_eval=..., angle_start_eval=..., show=...)
```

## 6. Unresolved ambiguities / flags for later agents

* **`AgentMemory` hidden-layer topology mapping** -- see section 1a above.
  This is the single most likely source of a silent behavioral mismatch;
  worth a specific python-reviewer check.
* **`n_episodes` robustness of `test_trainer_pendulum.py`** -- flagged in
  section 4. This is genuinely new RL-training coverage with no Java
  ground truth (the Java test is `@Disabled`); if it proves flaky, tune
  parameters rather than deleting/weakening per CLAUDE.md.
* **`ActionPendulum` ordinal/index mapping**: `get_all_actions()` order
  `[CCW, N, CW]` is load-bearing (network output column <-> action
  mapping). `test_agent_memory_fitting.py`'s `action_index()` helper
  resolves this via `ActionPendulum.get_all_actions().index(action)`
  rather than assuming a Python `Enum`'s declaration order matches --
  chapter-converter should preserve this exact order regardless of
  whichever Python construct (`Enum`, dataclass registry, etc.) it
  chooses for `ActionPendulum`.
* **Bandit `CpuTimer`**: per ch12-analysis.md section 4 (no prior chapter
  ports `CpuTimer`), `BanditTrainerDependencies` in these tests is
  constructed WITHOUT a timer field (`memory, environment,
  trainer_parameters, rand` only) -- if chapter-converter keeps a timer
  field for structural parity with Java, that is an additive change and
  should not break these tests as long as it's optional/keyword.
* **`test_runner_smoke.py`'s `runner_pendulum_trainer.main()` return
  shape** is an 8-tuple assumption
  (`trainer, dependencies, evaluator, is_fail, progress_axes,
  action_values_ax, eval_axes, heat_axes`) chosen to mirror Java's
  early-return-without-plotting branch structurally; if chapter-converter
  prefers a different (e.g. dict-based or dataclass) return shape, this
  test's unpacking will need a matching update -- flagged rather than
  silently guessed further, since Java has no return value at all here
  (`main` returns `void`).
