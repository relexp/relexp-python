# Chapter 4 Analysis (Java -> Python)

Analysis only. No Python or Java files were created or modified.

## 1. Chapter purpose

Chapter 4 covers **one-step temporal-difference control** — Q-Learning and
Sarsa — on three independent grid-world scenarios:

* **Cliff Walk** (`implem/cliff_walk`) — an 11x4 corridor with a row of
  "cliff" (fail) states along `y=0` (`x` in `[1,9]`) that end the episode
  with a large negative reward; the goal is the terminal cell `(10,0)`.
* **Treasure** (`implem/treasure`) — a 10x4 maze with walls, several fail
  cells, and two differently-rewarded goal cells (a "small" treasure at
  `(4,0)` worth 10, a "big" treasure at `(9,1)` worth 100).
* **Blocked Road Lane** (`implem/blocked_road_lane`) — a car that always
  moves one step forward in `x` each step while choosing N/S (change lane)
  or E (stay in lane); a fail state represents a blocked lane, with an
  optional stochastic (Normal-distributed) fail reward.

Unlike chapter 3 (policy evaluation of a *fixed* policy), chapter 4 is
**control**: the agent learns both a value function and an
epsilon-greedy behavior policy simultaneously, over full episodes (not
single-step samples). RL concepts demonstrated: Q-Learning (off-policy,
bootstraps off `max_a' Q(s',a')`) vs. Sarsa (on-policy, bootstraps off the
actually-chosen next action); epsilon-greedy exploration with a decaying
random-action probability; a decaying learning rate; TD-error clipping;
episode/step limits; effect of learning rate, discount factor, and reward
stochasticity on the learned policy.

## 2. Relevant Java files

### Domain (shared by all 3 scenarios) — CHAPTER

| File | Role |
|---|---|
| `domain/agent/AgentQLearningGrid.java` | `AgentGridI`; epsilon-greedy action choice via `ActionSelectorGrid`; TD target = `reward + gamma * max_a' Q(s',a')` (or just `reward` if terminal), via `ValueCalculator.calculateTargetValue` |
| `domain/agent/AgentSarsaGrid.java` | Same shape as Q-Learning agent, but TD target uses `Q(s', a_next)` where `a_next` is the actually-chosen next action (`experience.actionNext()`, must be present or throws) |
| `domain/trainer/TrainerOneStepTdQLearning.java` | Episode loop: `s = start; while not-terminal-and-not-too-many-steps: a = choose(s); sr = step(s,a); e = Experience.ofSars(s,a,sr); fit_agent_memory(e); s = sr.s_next` — records one `ProgressMeasures` per episode; drives an `AnimationGridI` (no-op via `AnimationDummy` in the non-animated runners) |
| `domain/trainer/TrainerOneStepTdSarsa.java` | Same episode loop shape, but chooses `a_next = choose(s_next, ei)` **before** building the experience (`ExperienceGrid.ofSarsa`), and carries `a = a_next` forward — the defining Sarsa difference (on-policy target using the action actually about to be taken) |
| `domain/animation/AnimationGridI.java`, `AnimationDummy.java` | Small `start/postStep/postEpisode` hook interface + no-op implementation. **Not required for Python** — CLAUDE.md: "Animations are not required." The trainers' `train(animation)` signature can simply drop the parameter (or accept an optional no-op) in Python. |

### Implem — one scenario per subpackage, each `core` + `factory` + `start_state_suppliers` — CHAPTER

**cliff_walk**:
* `core/EnvironmentCliff.java` — `EnvironmentGridI`; step off-grid clips to bounds (not wall-blocked — cliff has no walls); reward = terminal reward (if terminal) + move reward (additive).
* `core/InformerCliff.java` — `InformerGridParamsI`; `isWall` always `false`.
* `core/EnvironmentParametersCliff.java` — record: bounds, valid actions, terminal-non-fail states, fail states, `rewardAtFailPos`/`rewardAtGoalPos`/`rewardMove`.
* `factory/FactoryEnvironmentParametersCliff.java` — builds the 11x4 grid (`x` in `[0,10]`, `y` in `[0,3]`), fail states = row `y=0`, `x` in `[1,9]`, goal = `(10,0)`, `rewardAtFailPos=-100`, `rewardAtGoalPos=10`, `rewardMove=-1`.
* `factory/AgentGridParametersFactoryCliff.java` — `produceBase()` (discount 1.0, no TD clipping) and `sutton()` (default state-action value 10 to encourage exploration, `tdMax=10` clipping) — used by the runner.
* `factory/TrainerParametersFactoryCliff.java` — `produceDefault/produceFewEpisodes(1000)/produceManyEpisodes(5000)/produceHighLearningRateAndExploration` (lr 0.9->0.1, prob-random 0.9->0.01).
* `factory/CliffRunnerFactory.java` — builds `Dependencies(qlearning, sarsa)` (same base dependencies, Sarsa built via `.withAgent(AgentSarsaGrid...)`) and `Trainers(qlearning, sarsa)` with a `.train()` convenience method.
* `start_state_suppliers/StartStateSupplierCliffXis0RandomY.java` — **wired into the runner**: `x=0`, `y` uniformly random in `[yMin, yMax-1]` (note: exclusive of `yMax`, i.e. `RandUtil.getRandomIntNumber(min, max)` semantics are `[min, max)` — confirm this against the already-translated `RandUtil`-equivalent usage pattern, since Python's `random.randint` is inclusive on both ends and would need `max-1`).
* `start_state_suppliers/StartStateSupplierCliffLowerLeft.java` — fixed `(0,0)`. **Not wired into the main runner**, but is used directly by `TestTrainerQLearningCliff`.
* `start_state_suppliers/StartStateSupplierCliffRandomNotTerminal.java` — random `(x,y)` rejection-sampled until non-terminal. Alternative, unused by runner/tests except by name in docs.

**treasure**:
* `core/EnvironmentTreasure.java` — like Cliff's step, but additionally wall-blocks: if the post-action, post-clip candidate cell is a wall, the agent stays at `s` (not the clipped candidate).
* `core/InformerTreasure.java` — `rewardAtTerminalPos` for non-fail states calls `par.rewardAtGoalPos().apply(state)` — a **per-state reward function**, not a constant (see below).
* `core/EnvironmentParametersTreasure.java` — record; `rewardAtGoalPos` is `Function<StateGrid, Double>` (Java `Function`, not a `Double`) — Python should model this as a `Callable[[StateGrid], float]` field, not a plain float.
* `factory/EnvironmentParametersTreasureFactor.java` (note the Java class name typo: "Factor" not "Factory") — builds the 10x4 grid (`x` in `[0,9]`, `y` in `[0,3]`); walls = several row/column ranges (see file for exact set-builder calls); fail states = `{(7,3),(1,2),(1,0)}` union row `y=0`, `x` in `[5,8]`; goal states = `{(9,1), (4,0)}`; reward function: `(4,0) -> 10` (small treasure), else `100` (big treasure, i.e. `(9,1)`); `rewardAtFailPos=-100`, `rewardMove=-1`.
* `factory/FactoryAgentGridParametersTreasure.java` — `produceBase()` (default value 0) and `produceLowExpHighDefaultValue()` (default value 10, "low exploration" via optimistic initialization rather than higher `probRandom`).
* `factory/FactoryTrainerParametersTreasure.java` — `produceManyEpisodes(100_000)`, `...LittleExploration` (probRandom 0.1->0.01), `...MuchExploration` (probRandom 0.99->0.01).
* `factory/TreasureRunnerFactory.java` — `Dependencies(lowExploration, highExploration)` — **both use the same `agentParam=produceBase()`**; only the *trainer* parameters differ (`LittleExploration` vs `MuchExploration`), i.e. "low/high exploration" in the runner's naming refers to `probRandomActionStartAndEnd`, not the agent's default value (the `FactoryAgentGridParametersTreasure.produceLowExpHighDefaultValue()` variant exists but is **not actually used** by this factory — dead code from this runner's perspective, flagged as an ambiguity below). `Trainers(lowExploration, highExploration)`.
* `start_state_suppliers/StartStateSupplierTreasureMostLeft.java` — fixed `(0,1)`. **Wired into the runner.**
* `start_state_suppliers/StartStateSupplierRandom.java` — rejection-samples a random non-terminal/non-wall/non-fail state; rebuilds `InformerTreasure` fresh on every call (same "recompute every call" pattern flagged in ch3). Not wired into ch4's own runner.
* `start_state_suppliers/StartStateSupplierPositionGiven.java` — fixed given state, constructor-injected. Per `docs/chapter-04.md`, used by a **chapter 7** test, not by chapter 4 itself.

**blocked_road_lane**:
* `core/EnvironmentRoad.java` — `x` always advances by 1 regardless of action (`x_next = s.x()+1`); `y_next = s.y() + action.deltaY()`, then clipped to bounds (no wall-blocking). Reward = terminal reward (if terminal) **only if `isMove` is also considered separately** — actually reads: `reward = (terminal ? rewardAtTerminalPos : 0) + (isMovingNorthOrSouth(a) ? rewardMove : 0)`, i.e. **`rewardMove` is charged only when changing lanes (N/S), not when going straight (E)** — this is a materially different reward-shaping rule vs. Cliff/Treasure (where move reward is unconditional every step). Preserve this distinction exactly.
* `core/InformerRoadParams.java` — `rewardAtTerminalPos`: for fail states, **samples** from a Normal distribution (`NormalSampler(mean, std).generateSample()`) built from `par.rewardAtFailPos()` (a `MeanAndStd`); for non-fail terminal it returns `0.0` (the actual "reach goal" reward is folded into the always-`0.0` terminal branch here — goal reward for Road is effectively 0, unlike Cliff/Treasure's positive goal rewards; the "win" in Road is simply *not* failing).
* `core/EnvironmentParametersRoad.java` — record; `rewardAtFailPos` is a `MeanAndStd(mean, std)` (missing in Python core, see section 4).
* `factory/FactoryEnvironmentParametersRoad.java` — `produceRoadFixedFailReward()` (4x2 grid, `x` in `[0,3]`, `y` in `[0,1]`, actions `{N,E,S}` only — no `W`; terminal at `(3,0)`; fail at `(3,1)`; `rewardAtFailPos=MeanAndStd(-100,0)` i.e. deterministic; `rewardMove=-1`) and `produceRoadRandomReward()` (same but `std=30`, i.e. stochastic fail reward — this is the "version with a stochastic fail reward" mentioned in `docs/chapter-04.md`).
* `factory/AgentGridParametersFactoryRoad.java` — `produceBase()` (discount 1.0) and `produceDiscD9()` (discount 0.9).
* `factory/TrainerParametersFactoryRoad.java` — `produceDefault`, `produceHighLearningRateAndExploration` (lr 0.9->0.1, probRandom 0.9->0.01), `produceHighLearningLowExploration` (probRandom 0.1->0.01), `produceLowLearningHighExploration` (lr 0.1->0.1, i.e. **constant** low lr, probRandom still 0.9->0.01 inherited).
* `factory/RoadRunnerFactory.java` — `Dependencies(qlHighLearning, qlLowLearning, qlHighLearningDiscD9, qlStochasticFailReward)` — all four built from one `baseDep` via `.with*` overrides (trainer params, agent [for discount], environment [for stochastic reward]); also a separate `animation(nEpisodes)` factory method used only by the animated runner (out of scope, see above).
* `start_state_suppliers/StartStateSupplierRoadMostLeftAnyLane.java` — random pick from `{(0,0),(0,1)}`. **Wired into the runner.**
* `start_state_suppliers/StartStateSupplierRoadXPos1AnyLane.java` — random pick from `{(1,0),(1,1)}`. Not wired into the runner, but has a dedicated Java test (`TestStartStateSupplierRoadXPos1AnyLane`).

### Plotting — CHAPTER (built on shared `core.plotting_rl.chart`)

* `plotting/GridEnvironmentPlotter.java` — static-layout viewer: for each cell, classifies as wall (`X`)/terminal-non-fail (`T`)/fail (`F`)/other (`.`) and renders as a text-annotated heat map via `core.plotting_rl.chart.GridPlotHelper.getStringTextChart`. Used stand-alone by `RunnerPlotterGridEnvironment` (no training).
* `plotting/GridPlotShowAndSave.java` — the common post-training step for all 3 non-animated runners: builds a `core.plotting_rl.chart.GridAgentPlotter` (policy heat map — best action per state as an arrow string; state-value heat map — rounded `agent.readValue(state)`) and a `core.plotting_rl.progress_plotting.PlotterProgressMeasures` (return + TD-error curves over episodes, smoothed into an error band over `N_WINDOWS=10` windows).

### Runner — CHAPTER (`src/run/java/ch4`)

6 files, see section 3.

### Test — TEST (`src/test/java/chapters/ch4`)

5 files, see section 7.

### Animation — out of scope

`chapters.ch4.implem_animation.{AnimationRoad, AnimationTreasure}` and the domain `AnimationGridI`/`AnimationDummy` hook exist to drive a live Swing animation. Per CLAUDE.md ("Animations are not required"), these should **not** be translated; the two animated runners (`RunnerTrainerRoadAnimation`, `RunnerTrainerTreasureAnimation`) likewise should not get a Python equivalent. The trainers' `train(animation)` parameter can be dropped or made optional in Python (a plain `train()` with no animation hook is sufficient, since `AnimationDummy` is a no-op anyway).

## 3. Runnable examples

* **`RunnerPlotterGridEnvironment`** — builds all three environments directly (Road/Cliff/Treasure, in that list order) via their `implem.*.core`/`factory` classes and plots **one** of them (selected by a static `INDEX_ENVIRONMENT_TO_SHOW` field, default `2` = Treasure) as a static layout heat map via `GridEnvironmentPlotter`. No training. Good starting point (per `docs/chapter-04.md`'s "Where to Start").
* **`RunnerTrainersCliff`** — builds `CliffRunnerFactory.Dependencies` (shared base dependencies, Q-Learning vs. Sarsa via `.withAgent`), trains both (`trainers.train()`), then calls `GridPlotShowAndSave.showAndSavePlots` twice (once per agent) with `NOF_DIGITS=0`.
* **`RunnerTrainerTreasure`** — builds `TreasureRunnerFactory.Dependencies` (low- vs. high-exploration trainer params, same agent params), trains both, plots both with `NOF_DIGITS=0`.
* **`RunnerTrainerRoad`** — builds `RoadRunnerFactory.Dependencies` (4 variants: high-lr, low-lr, high-lr+discount-0.9, stochastic-fail-reward), trains all four, plots all four with `NOF_DIGITS=2`.
* **`RunnerTrainerRoadAnimation`**, **`RunnerTrainerTreasureAnimation`** — animated single-run variants; **out of scope** per section 2 above.

All three non-animated runners follow the same shape: `setUp()` (factory builds dependencies + trainers) -> `trainers.train()` -> `plot()` (calls `GridPlotShowAndSave.showAndSavePlots` once per trained variant, passing `dependencies.<x>()`, `trainers.<x>().getRecorder()`, a filename suffix, `NOF_DIGITS`, the picture output path, and plot config). A faithful Python translation should mirror this `main(..., show=True) -> results` shape used by ch2/ch3's runners (returning dependencies/trainers/axes rather than only side-effecting), per the project's established runner-testability convention.

## 4. Required core dependencies

### Already translated in `src/core/gridrl/` (reuse directly, no changes needed)

`ActionGrid`, `EnvironmentGridI`, `InformerGridParamsI`, `StartStateSupplierGridI`, `StateGrid`, `StateValueMemoryGrid` (not used by ch4's agents but present), `StepReturnGrid`.

### Missing — must be added to `src/core/gridrl/` (this is the bulk of ch4's core work; none of it is chapter-4-specific, all of it is chapters 4-7's shared control/training foundation per `docs/CODE_ORGANIZATION.md` and `docs/chapter-04.md`'s "Shared Code" section)

* `AgentGridI` — structural interface (`Protocol`, no default logic): `choose_action(state, prob_random)`, `choose_action_no_exploration(state)`, `fit_memory(experience, learning_rate)`, `calculate_value_target(experience)`, `read_value(state)`, `read(state, action)`, `get_number_of_items_in_memory()`, `agent_parameters` (property).
* `AgentGridParameters` — frozen dataclass: `environment_name: str`, `default_value_state_action: float`, `discount_factor: float`, `td_max: float` (`tdMax` clipping threshold; "no clipping if large" — Python should use `float("inf")` where Java uses `Double.MAX_VALUE`, functionally equivalent for clipping purposes since `abs(x) < inf` is always true).
* `ExperienceGrid` — frozen dataclass: `state`, `action`, `step_return`, `action_next: ActionGrid | None` (Java's `Optional<ActionGrid>`; Python idiom = `Optional[ActionGrid]` defaulting to `None`), with `of_sars(state, action, sr)` / `of_sarsa(state, action, sr, action_next)` factories and derived properties `reward()`, `is_transition_to_terminal()`, `is_transition_to_fail()`, `state_next()`, `is_action_next_present()`.
* `StateActionGrid` — frozen dataclass `(state, action)`, hashable (used as dict key in `StateActionMemoryGrid`), `.of(state, action)` factory.
* `ActionSelectorGrid` — epsilon-greedy action selection: `choose_action_epsilon_greedy(state, prob_random, memory)` — random draw < `prob_random` picks uniformly from `informer.get_valid_actions()`, else picks the action achieving `memory.get_value_of_best_action(state)` (first match, ties broken by iteration order of valid actions).
* `StateActionMemoryGrid` — dict-backed `{StateActionGrid: float}` memory: `read(state, action)`/`read(sa)` (default = `agent_parameters.default_value_state_action`), `get_number_of_fitted_state_actions()`, `read_action_values_in_state(state) -> dict[ActionGrid, float]`, `get_value_of_best_action(state) -> float` (max over `read_action_values_in_state`), `fit(state, action, value_tar, learning_rate) -> float` (error, **clipped** to `[-td_max, td_max]` via `core.util.math_util.clip` — reuse existing, requires `td_max > 0` else raises), `write`.
* `TrainerGridParameters` — dataclass: `environment_name`, `n_steps_max`, `n_episodes`, `n_steps_horizon` (unused by ch4's one-step trainers, but part of the shared record — carries forward for later multi-step chapters), `learning_rate_start_and_end: tuple[float,float]`, `prob_random_action_start_and_end: tuple[float,float]`, `penalty_action_correction: float` (unused by ch4, used by chapter 7's safety layer). `new_default()` factory: `("TBD", 100, 5000, 5, (0.9,0.1), (0.1,0.01), 1.0)`.
* `TrainerGridI` — structural interface: `get_recorder()`, `get_dependencies()`, `train(animation)` (or `train()` if the animation param is dropped per section 2).
* `TrainerGridDependencies` — the biggest new piece; a **mutable** bundle (Java record but the object is used stateful — `experiences` list is cleared/appended, `counters` mutate) wrapping: `agent`, `environment`, `trainer_parameters`, `start_state_supplier`, `informer_params`, plus **derived** state built by its `.of(...)` factory: `lr_and_prob_rand_decay` (two `LogarithmicDecay` schedules, one for learning rate, one for `prob_random`, both driven off `trainer_parameters`), `counters` (step + episode counters), `timer` (`CpuTimer`, can likely be simplified/omitted in Python — see below), `experiences: list[ExperienceGrid]`. Exposes convenience methods used directly by the two trainers' episode loops: `get_start_state()`, `is_terminal(s)`, `get_nof_episodes()`, `max_nof_steps()`, `is_correct_environment_names_for_parameters()` (validates agent/trainer-params/start-state-supplier all reference the same `environment.name()` — used by `TrainerOneStepTdQLearning.of(...)`'s precondition, **not** by the Sarsa trainer's `.of(...)` — this asymmetry is a real Java inconsistency, not a translation error; flagged in section 6), `choose_action(s, ei)`, `learning_rate(ei)`, `prob_random(ei)`, `update_agent_memory_from_experience(e, ei)`, `not_terminal_state_and_not_too_many_steps(s)`, `increase_step_counter()`, `take_action(s, action)`, `reset_before_episode()` (clears step counter + experiences list), `clear_timer()`, `save_experience_for_recording(e)`, `get_progress_measures()` (builds one `ProgressMeasures` from the accumulated per-episode `experiences`, see below).
* `EpisodeGridInfo` — tiny helper: `n_experiences()`, `rewards() -> list[float]`, `sum_rewards()`, `n_steps()` (== `n_experiences()`). Only used internally by `ProgressMeasuresExtractorGrid`.
* `StartStateGridSupplierI` — **all 8 of chapter 4's start-state suppliers implement this interface (not `StartStateSupplierGridI`)**. See risk note below — the ch3-analysis explicitly called `StartStateGridSupplierI` a "near-duplicate...appears to be legacy/unused" and skipped translating it; chapter 4 actually uses it exclusively. Its signature (`environment_name()`, `get_start_state()`) is structurally identical to the already-translated `StartStateSupplierGridI` Protocol, so **no new class is strictly needed** — Python's structural typing means the existing `StartStateSupplierGridI` Protocol already accepts every ch4 start-state supplier. Recommend not adding a second identical Protocol; just reuse `StartStateSupplierGridI` for ch4's suppliers too (document the Java-side duplication as a documentation/organization inconsistency, matching the "report the inconsistency" instruction in CLAUDE.md).

### Missing — from `core.plotting_rl.progress_plotting` (progress **recording**, not just plotting — this data structure is populated inside the trainer's episode loop via `TrainerGridDependencies.get_progress_measures()`, so it is a **training-time dependency**, not a cosmetic plotting-only concern like ch3's `ChartSaver`/`StringTextChartFactory`)

* `ProgressMeasures` — a "bag of optional-shaped" per-episode summary: `sum_rewards`, `n_steps`, `td_error`, `td_best_action`, plus fields chapter 4 never populates (`td_error_clipped`, `grad_mean`, `grad_mean_clipped`, `std_actor`, `n_memory`) — needed only for other chapters (gradient-based agents in ch8-14). A dataclass with all fields optional/defaulted is the natural fit; do not over-build the unused fields, just make them `Optional[float] = None`.
* `RecorderProgressMeasures` — `list[ProgressMeasures]` wrapper: `empty()`, `add(pm)`, `clear()`, `is_empty()`, `trajectory(measure_enum) -> list[float]` (looks up a per-measure extractor function from a fixed dict).
* `ProgressMeasureEnum` — enum with `.description` strings (`RETURN`, `N_STEPS`, `TD_ERROR`, `TD_ERROR_CLIPPED`, `GRADIENT_ACTOR_MEAN`, `GRADIENT_ACTOR_MEAN_CLIPPED`, `STD_ACTOR`, `TD_BEST_ACTION`, `SIZE_MEMORY`) — only `RETURN` and `TD_ERROR` are actually plotted by ch4 (`GridPlotShowAndSave`), but the enum itself is small and cheap to translate in full for forward compatibility.
* `ProgressMeasuresExtractorGrid` — builds one `ProgressMeasures` from a list of `ExperienceGrid` accumulated during an episode: for each experience, `td = abs(agent.calculate_value_target(e) - agent.read(e.state, e.action))` and `td_best_action = abs(value_target - agent.read_value(e.state))`; averages both lists; combines with `EpisodeGridInfo`'s `sum_rewards`/`n_steps`. **This directly determines the "TD error" curve plotted by every ch4 runner — must be translated exactly, not approximated.**

### Missing — `core.learninggadgets` (small, used only inside `TrainerGridDependencies`)

* `LrAndProbRandDecay` — a pair of `LogarithmicDecay` schedules (learning rate, prob-random), built from `TrainerGridParameters.learning_rate_start_and_end` / `.prob_random_action_start_and_end` / `.n_episodes`. `LogarithmicDecay` itself is **already translated** (`src/core/gadget/math/logarithmic_decay.py`, from chapter 3) — reuse directly.
* `StepAndEpisCounter` — pair of `Counter`s (step counter capped at `n_steps_max`, episode counter capped at `n_episodes`). `core.foundation.gadget.cond.Counter` itself is **missing** — small (`increase()`, `reset()`, `is_not_exceeded()`, `get_count()`, `of_max_count(max)`, `empty()`); not yet located/read in this analysis pass (needs a quick read before translating `TrainerGridDependencies`) but is trivial (an int counter with a max-cap check).

### Missing — `core.foundation.gadget.training.ValueCalculator`

Pure static/utility functions, no state: `calculate_single_step_value(reward, discount, value_next) = reward + discount*value_next`; `calculate_target_value(is_terminal, reward, q_next_max, discount) = reward if is_terminal else calculate_single_step_value(...)` — **this is the exact function both `AgentQLearningGrid.calculate_value_target` and `AgentSarsaGrid.calculate_value_target` call**, so it is a genuine shared dependency, not chapter-local. Small enough to be a handful of free functions in `src/core/gadget/training/value_calculator.py` (chapter 2's `train_data.py` already established `src/core/gadget/training/` as a module).

### Missing — `core.foundation.gadget.math.MeanAndStd` and `core.foundation.gadget.normal_distribution.NormalSampler`

Needed only by the Road scenario's stochastic fail reward. `MeanAndStd` — trivial frozen dataclass `(mean, std)` with a `std >= 0` validation. `NormalSampler` — thin wrapper around `random.gauss(mean, std)` (Python stdlib) or `numpy.random.normal`; no need for a dedicated class in Python, could be a one-line function, but a small `MeanAndStd`-adjacent helper keeps parity with the Java structure and the "no unseeded randomness surprises" concern flagged in ch3 (Road's stochastic-fail-reward variant is explicitly meant to demonstrate reward stochasticity, so keep it genuinely random/unseeded in the runner, matching Java's `new Random()` with no fixed seed).

### Missing — `core.foundation.gadget.timer.CpuTimer`

Used by `TrainerGridDependencies`/the two trainers purely for logging elapsed wall-clock time (`timer.printInMs()`, `.timeInSecondsAsString()`) — **no RL-behavioral role**. Per CLAUDE.md's plotting/runner guidance (preserve *behavior*, not incidental Java ceremony), this is a good candidate to **drop or trivially inline** (e.g. Python's `time.perf_counter()` directly in the runner, if elapsed-time reporting is wanted at all) rather than translating a full `CpuTimer` class — flagged as a judgment call for the core-converter/chapter-converter, not a hard requirement.

### Not needed (checked, not used by ch4)

`EnvironmentGridParametersI` (each scenario defines its own parameters record directly, does not implement this interface), `GridActionProperties`/`VariablesGrid` (already folded into the existing `ActionGrid`/`StateGrid` translations per ch3's precedent), `core.nextlevelrl`, most of `core.plotting_core`/`core.animation` (see section 8).

## 5. Architecture / dependency flow

```
run (RunnerTrainersCliff / RunnerTrainerTreasure / RunnerTrainerRoad, src/run/java/ch4)
  -> factory (chapters.ch4.implem.<scenario>.factory:
              *RunnerFactory, FactoryEnvironmentParameters*, AgentGridParametersFactory*, TrainerParametersFactory*)
    -> implem/core (chapters.ch4.implem.<scenario>.core: Environment*, Informer*, EnvironmentParameters*)
      -> core.gridrl (StateGrid, ActionGrid, StepReturnGrid, InformerGridParamsI, EnvironmentGridI)
    -> domain (chapters.ch4.domain.agent: AgentQLearningGrid / AgentSarsaGrid)
      -> core.gridrl (AgentGridI, AgentGridParameters, StateActionMemoryGrid, ActionSelectorGrid, ExperienceGrid)
      -> core.foundation.gadget.training.ValueCalculator
    -> domain.trainer (TrainerOneStepTdQLearning / TrainerOneStepTdSarsa) -- the episode training loop
      -> core.gridrl.TrainerGridDependencies (start state, action choice, TD update, progress recording)
        -> core.learninggadgets (LrAndProbRandDecay, StepAndEpisCounter)
        -> core.plotting_rl.progress_plotting (RecorderProgressMeasures, ProgressMeasuresExtractorGrid)
  -> plotting (chapters.ch4.plotting.GridPlotShowAndSave, GridEnvironmentPlotter)
    -> core.plotting_rl.chart (GridAgentPlotter, GridPlotHelper)
    -> core.plotting_rl.progress_plotting.PlotterProgressMeasures
```

`CliffRunnerFactory`/`TreasureRunnerFactory`/`RoadRunnerFactory` each build one or more `TrainerGridDependencies` bundles (differing only in agent params, trainer params, or environment — built via `TrainerGridParameters`/`AgentGridParameters`'s `.with*` wither pattern off a shared base), wrap them in trainers, and the runner calls `.train()` on all of them before handing the recorders to `GridPlotShowAndSave`.

Chapter 4's own `EnvironmentTreasure`/`EnvironmentParametersTreasureFactor`/`StartStateSupplierTreasureMostLeft` are reused directly by chapter 6 (multi-step agents) and chapter 7 (safety-layer trainer) — so, as with chapter 3's splitting-path environment, the Treasure scenario's Python translation should be written as clean, reusable code, not something a later-chapter translator has to duplicate or patch around.

## 6. Behavior that must be preserved

**Q-Learning vs. Sarsa target (the core algorithmic distinction)**:
* Q-Learning: `target = reward` if terminal, else `reward + gamma * max_a' Q(s',a')` — off-policy, independent of what action is actually taken next.
* Sarsa: `target = reward` if terminal, else `reward + gamma * Q(s', a_next)` where `a_next` is the action **actually chosen** for the next step (computed *before* the experience is recorded, in `TrainerOneStepTdSarsa`'s loop) — on-policy. `AgentSarsaGrid.calculate_value_target` **raises/requires** `action_next` to be present (mirrors Java's `Preconditions.checkArgument`); building a `Sarsa` experience via `ExperienceGrid.of_sars` (missing `action_next`) instead of `of_sarsa` is a translation bug, not a valid variant.

**Episode loop ordering — Q-Learning** (`TrainerOneStepTdQLearning.train`): per episode: `s = start_state`; reset step counter + experience buffer; while `not terminal(s) and steps not exceeded`: `a = choose(s, ei)` (epsilon-greedy with `ei`-indexed decaying `prob_random`) -> `sr = step(s,a)` -> build `Experience.of_sars(s,a,sr)` -> **fit agent memory immediately** (online, not batched) using `ei`-indexed decaying learning rate -> `s = sr.s_next` -> increment step counter -> append experience to the recording buffer. After the loop, record one `ProgressMeasures` (built from the whole episode's buffered experiences) into the recorder.

**Episode loop ordering — Sarsa** (`TrainerOneStepTdSarsa.train`): per episode: `s = start_state`; `a = choose(s, ei)` (chosen **once, before** the loop, unlike Q-Learning); reset step counter + experience buffer; while `not terminal(s) and steps not exceeded`: `sr = step(s,a)` -> `a_next = choose(sr.s_next, ei)` -> build `Experience.of_sarsa(s,a,sr,a_next)` -> fit agent memory immediately -> `s = sr.s_next; a = a_next` -> increment step counter -> append to buffer. Same per-episode `ProgressMeasures` recording at the end. **Note**: Sarsa's `train` calls `recorder.clear()` **twice** in a row at the top (`recorder.clear(); d.clearTimer(); recorder.clear();`) — harmless (idempotent), but a literal quirk worth noting, not "fixing" into a single call unless the translator judges it not worth preserving literally (it has zero behavioral effect either way).

**Learning rate / exploration decay**: both `learning_rate(ei)` and `prob_random(ei)` are `LogarithmicDecay.calc_out(ei)` calls, indexed by **episode index**, not step index — i.e. within a single episode, the learning rate and epsilon are constant across all steps; they only decay episode-over-episode. This matters for a correct translation (do not accidentally index by cumulative step count).

**TD-error clipping**: `StateActionMemoryGrid.fit` clips the raw TD error to `[-td_max, td_max]` *before* applying the learning-rate update (`err = clip(target - old, -td_max, td_max); new = old + lr*err`) — this clipping happens **inside the memory's `fit`**, not in the agent or trainer. `td_max` is per-agent-parameters (`AgentGridParameters.td_max`), and most factories set it to "no clipping" (`Double.MAX_VALUE` / Python `float('inf')`) except Cliff's `sutton()` variant (`td_max=10`, deliberately clipping) — preserve this per-scenario difference exactly, it changes the actual learned values for Cliff's Sutton-book-style agent.

**Reward shaping differs per scenario — do not generalize a single "reward = terminal + move" formula**:
* Cliff & Treasure: `reward = (terminal ? reward_at_terminal_pos(s_next) : 0) + reward_move` — move reward charged **every step**, terminal reward added on top when terminal.
* Road: `reward = (terminal ? reward_at_terminal_pos(s_next) : 0) + (is_moving_N_or_S ? reward_move : 0)` — move reward charged **only when changing lanes**, not when going straight (E). This is a genuine, scenario-specific difference in the reward function's shape, confirmed directly from `EnvironmentRoad.getReward`/`isMovingSouthOrNorth` — translate each scenario's `step()` independently, do not factor out a shared "grid step reward" helper that assumes Cliff/Treasure's unconditional-move-reward shape.
* Road's terminal (non-fail) reward is always `0.0` (reaching the goal has no bonus, only avoiding the cliff/fail state matters) — unlike Cliff (`+10`) and Treasure (`+10`/`+100`).

**Wall-blocking is scenario-specific**: only Treasure's environment wall-blocks (falls back to the pre-move state `s`, not the clipped candidate, if the candidate cell is a wall); Cliff and Road have no wall concept (`is_wall` always returns `False` for both their informers) and simply clip to grid bounds.

**Stochastic fail reward (Road only)**: `InformerRoadParams.reward_at_terminal_pos` for a fail state **samples fresh from `Normal(mean, std)` on every call** (not a fixed value) when `std > 0` (the `produceRoadRandomReward()` variant, `std=30`); the `produceRoadFixedFailReward()` variant uses `std=0`, which degenerates to a deterministic `mean` (Normal with `std=0` always samples exactly `mean`). Both variants go through the *same* sampling code path — do not special-case `std==0` as "skip sampling," since Java doesn't (Python: `random.gauss(mean, 0)` correctly returns `mean` deterministically, so no special-casing needed either).

**`TrainerOneStepTdQLearning.of(...)` validates dependency consistency; `TrainerOneStepTdSarsa.of(...)` does not** — `TrainerOneStepTdQLearning.of` calls `Preconditions.checkArgument(dependencies.isCorrectEnvironmentNamesForParameters(), ...)`, checking that the agent's/trainer-params'/start-state-supplier's `environment_name` all match the environment's `name()`; `TrainerOneStepTdSarsa.of` has no such check. This is a genuine Java asymmetry (likely an oversight, not intentional), not something to "fix" silently — translate both `.of(...)` factories exactly as they are (QL validates, Sarsa doesn't), and flag the asymmetry as-is rather than adding a check Java doesn't have.

**Start-state sampling ranges use exclusive upper bounds**: every `RandUtil.getRandomIntNumber(min, max)` call across the ch4 start-state suppliers samples from `[min, max)` (confirmed against chapter 3's precedent of `RandUtil` = thin `Math.random()`-based helper) — e.g. Cliff's `StartStateSupplierCliffXis0RandomY` samples `y` in `[yMin, yMax-1]` inclusive, i.e. **excludes the top row** `y=yMax` from being a start state. Python's `random.randint(a,b)` is inclusive on both ends, so a literal translation must use `random.randint(min, max-1)` (or `random.randrange(min, max)`), not `random.randint(min, max)`, to match Java's exclusive-upper-bound semantics exactly.

**Treasure's "low/high exploration" naming refers to the *trainer's* `prob_random` schedule, not the agent's default Q-value** — see section 4's `TreasureRunnerFactory` note; both trained variants use the *same* agent parameters (`FactoryAgentGridParametersTreasure.produceBase()`), only `TrainerGridParameters.prob_random_action_start_and_end` differs (`0.1->0.01` vs `0.99->0.01`). Do not wire in `produceLowExpHighDefaultValue()` under the belief it's "the low-exploration variant" — it exists in the Java factory but is genuinely unused by `TreasureRunnerFactory.produceDependencies()`.

## 7. Existing Java tests

* `TestEnvironmentCliff.java` — `EnvironmentCliff.step` from `(0,0)`: N (valid, non-terminal), W (clips back to `(0,0)`, i.e. can't go below `x=0`), E (steps onto a fail/cliff cell at `(1,0)`, terminal+fail, reward = fail-reward + move-reward), and from `(10,1)` stepping S onto the goal `(10,0)` (terminal, non-fail, reward = goal-reward + move-reward), and moving N at the top row (`y=yMax`) stays in place (reward = move-reward only, non-terminal).
* `TestEnvironmentRoad.java` — `EnvironmentRoad.step` from `(0,0)`: E (x increases, non-terminal), N (both x,y increase, since x always advances); from `(2,0)` stepping E reaches terminal `(3,0)` with **reward 0** (not moving N/S, so no move-reward charged — directly confirms the road's conditional move-reward rule); from `(2,1)` stepping E reaches fail `(3,1)` with reward = the (possibly-stochastic) fail reward; from `(1,1)` (top row) stepping N stays at `y=1`, `x` still advances to `2`, reward = move-reward only (confirms move-reward **is** charged when N/S is chosen, even if the position doesn't actually change due to clipping).
* `TestTrainerQLearningCliff.java` — trains a Q-Learning agent on Cliff for 1000 episodes (`AgentGridParametersFactoryCliff.produceBase()`, high-lr/high-exploration trainer params, `StartStateSupplierCliffLowerLeft`) and asserts specific learned `Q(s,a)` values with tolerances (`LOW_TOL=2`, `HIGH_TOL=3`) at several state-action pairs near the cliff edge and goal — this is a genuine convergence/correctness test, not just a smoke test; a Python port needs the exact same seed-independent tolerance-based assertions (values depend on random exploration, so exact-value assertions would be flaky; Java's tolerances already account for this).
* `TestTrainersRoad.java` — trains both Q-Learning and Sarsa on Road for 100 episodes each (`AgentGridParametersFactoryRoad.produceBase()`, high-lr trainer params, `StartStateSupplierRoadMostLeftAnyLane`) and asserts: (a) `recorder.measuresList.size() == n_episodes` and `>0` fitted state-actions; (b) specific `Q(s,a)` values at several states with tolerance; (c) the greedy policy's chosen action at several states matches an expected action. Notably **both `dependenciesQL` and `dependenciesSarsa` are built with `AgentQLearningGrid.of(...)`, not `AgentSarsaGrid.of(...)`**, despite the variable/method naming (`dependenciesSarsa`, `trainerSarsa_...`) — only the **trainer** differs (`TrainerOneStepTdQLearning` vs `TrainerOneStepTdSarsa`), the **agent** is Q-Learning in both cases. This looks like a real bug/naming inconsistency in the Java test (the "Sarsa" test doesn't actually exercise `AgentSarsaGrid` at all) — flag this explicitly; do not silently "fix" it when porting (translate literally, matching Java's actual behavior, but call out the discrepancy in the test-writer/conversion notes since it affects what the "Sarsa" test is actually validating).
* `TestStartStateSupplierRoadXPos1AnyLane.java` — confirms `environment_name()` returns `"Road"`, `get_start_state()` returns one of `{(1,0),(1,1)}`, and over 100 calls **both** outcomes occur at least once (statistical, not exact — same style as ch3's random-policy tests).

No existing Java test covers Treasure's environment/trainer directly in `src/test/java/chapters/ch4` (the Treasure environment is only indirectly exercised via chapter 6/7 code paths per `docs/chapter-04.md`) — a Python test-writer should add basic step/reward/terminal coverage for `EnvironmentTreasure` even though there's no literal Java test to port, per CLAUDE.md's "add small behavioral tests when useful."

## 8. Plotting behavior

**Static layout heat map (`GridEnvironmentPlotter`, used by `RunnerPlotterGridEnvironment`)**: one cell per grid position, classified `X` (wall) / `T` (terminal-non-fail) / `F` (fail) / `.` (ordinary) via a `(is_wall, is_terminal, is_fail)` -> label lookup, rendered as a text-annotated heat map — same *shape* as chapter 3's `StateValueMemoryPlotter` (text-in-cell heat map), reusable pattern.

**Post-training heat maps + progress curves (`GridPlotShowAndSave`, used by all 3 non-animated runners)**:
* **Policy heat map**: one cell per non-terminal/non-wall state showing `agent.choose_action_no_exploration(state)` as its arrow-symbol string (`str(ActionGrid)` already returns the Unicode arrow, per the existing Python `ActionGrid` translation); terminal/wall cells show `.`.
* **State-value heat map**: same cell layout, but showing `agent.read_value(state)` (== `max_a Q(s,a)`, the greedy value) rounded to `NOF_DIGITS` decimal places (`0` for Cliff/Treasure, `2` for Road).
* **Progress curves**: `RETURN` (sum of per-episode rewards) and `TD_ERROR` (average per-episode `|target - Q(s,a)|`, from `ProgressMeasuresExtractorGrid`), each plotted as a smoothed error-band line chart over `N_WINDOWS=10` windows spanning all episodes (x-axis = "Episode", y-axis = the measure's description string). This is the *training progress* signal — the most directly RL-educational plot in the chapter (shows learning converging/not converging), and must be preserved semantically even if the exact XChart error-band smoothing implementation is simplified to, e.g., a rolling-window mean+std band in Matplotlib.

**Design-decision carried over from chapter 3**: no shared `src/core` plotting layer exists yet, established deliberately in ch3-conversion-notes.md. Chapter 4's plotting has **more genuine cross-chapter reuse potential** than chapter 3's did, though: `GridAgentPlotter`/`GridPlotHelper` live in Java's shared `core.plotting_rl.chart` package (not chapter-specific) specifically *because* the "heat map of a grid agent's policy/values" pattern is meant to be reused — and `docs/CODE_ORGANIZATION.md` confirms `core.plotting_rl.chart.GridAgentPlotter`/`GridPlotHelper` are chapter-4-introduced but chapter-generic. However, a repo-wide grep shows **no later chapter actually reuses `GridAgentPlotter`/`GridPlotHelper` directly** — chapter 6 builds its own `GridAgentPlotterMultiStep` instead of extending the chapter-4 one. Given this, and consistent with ch3's precedent + CLAUDE.md's "avoid inventing infrastructure ahead of demonstrated need," the recommendation is to build ch4's heat-map/progress-curve plotting as **chapter-local** Matplotlib functions (`src/chapters/ch4/plotting/`), following the ch2/ch3 pattern, rather than pre-emptively creating a `src/core/plotting` package — but this is explicitly a judgment call for chapter-converter to make, not a hard requirement, since the *progress-measure recording* (`RecorderProgressMeasures`/`ProgressMeasures`/`ProgressMeasuresExtractorGrid`, section 4) — as opposed to the *plotting* of it — genuinely does belong in `src/core` regardless of this decision, since it's populated during training, not just at report time.

## 9. Suggested Python files

Core (new, in `src/core/gridrl/`, extending the chapter-3-established package):
* `agent_grid.py` — `AgentGridI` (Protocol).
* `agent_grid_parameters.py` — `AgentGridParameters` (frozen dataclass).
* `experience_grid.py` — `ExperienceGrid` (frozen dataclass).
* `state_action_grid.py` — `StateActionGrid` (frozen dataclass).
* `action_selector_grid.py` — `ActionSelectorGrid`.
* `state_action_memory_grid.py` — `StateActionMemoryGrid`.
* `trainer_grid_parameters.py` — `TrainerGridParameters` (dataclass + `new_default()`).
* `trainer_grid_i.py` — `TrainerGridI` (Protocol).
* `trainer_grid_dependencies.py` — `TrainerGridDependencies` (the large stateful bundle).
* `episode_grid_info.py` — `EpisodeGridInfo`.

Core (new, elsewhere in `src/core/`):
* `src/core/gadget/training/value_calculator.py` — `calculate_single_step_value`, `calculate_many_steps_value`, `calculate_advantage`, `calculate_temporal_difference_error`, `calculate_target_value` (only the last two are actually used by ch4; translate the rest too since they're trivial one-liners other chapters will need).
* `src/core/gadget/cond/counter.py` — `Counter` (needs a quick Java read before writing; used only via `StepAndEpisCounter`).
* `src/core/learninggadgets/lr_and_prob_rand_decay.py`, `step_and_epis_counter.py` — thin pairs built off `TrainerGridParameters`/`Counter`/`LogarithmicDecay` (existing).
* `src/core/plotting_rl/progress_plotting/progress_measures.py`, `recorder_progress_measures.py`, `progress_measure_enum.py`, `progress_measures_extractor_grid.py` — the training-time progress-recording stack (see section 4/8 — this belongs in core regardless of where the *plotting* code ends up).
* `src/core/gadget/math/mean_and_std.py` — `MeanAndStd`.

Chapter 4 (`src/chapters/ch4/`):
* `domain/agent/agent_q_learning_grid.py`, `agent_sarsa_grid.py`.
* `domain/trainer/trainer_one_step_td_q_learning.py`, `trainer_one_step_td_sarsa.py`.
* `implem/cliff_walk/core/environment_cliff.py`, `informer_cliff.py`, `environment_parameters_cliff.py`.
* `implem/cliff_walk/factory/factory_environment_parameters_cliff.py`, `agent_grid_parameters_factory_cliff.py`, `trainer_parameters_factory_cliff.py`, `cliff_runner_factory.py`.
* `implem/cliff_walk/start_state_suppliers/...` (3 suppliers, one module or split, following ch3's "small enough to share a module" precedent).
* `implem/treasure/core/environment_treasure.py`, `informer_treasure.py`, `environment_parameters_treasure.py`.
* `implem/treasure/factory/environment_parameters_treasure_factory.py` (fix the Java "Factor" typo in the Python name), `factory_agent_grid_parameters_treasure.py`, `factory_trainer_parameters_treasure.py`, `treasure_runner_factory.py`.
* `implem/treasure/start_state_suppliers/...` (3 suppliers).
* `implem/blocked_road_lane/core/environment_road.py`, `informer_road_params.py`, `environment_parameters_road.py`.
* `implem/blocked_road_lane/factory/factory_environment_parameters_road.py`, `agent_grid_parameters_factory_road.py`, `trainer_parameters_factory_road.py`, `road_runner_factory.py`.
* `implem/blocked_road_lane/start_state_suppliers/...` (2 suppliers).
* `plotting/grid_environment_plotter.py`, `grid_plot_show_and_save.py` (or a `grid_agent_plotter.py` module if the heat-map code is factored out for reuse across the 3 runners, as it is in Java).

Runners (`run/ch4/`):
* `runner_plotter_grid_environment.py`, `runner_trainers_cliff.py`, `runner_trainer_treasure.py`, `runner_trainer_road.py`.

Tests (`tests/chapters/ch4/`, plus `tests/core/gridrl/`):
* `tests/core/gridrl/test_state_action_memory_grid.py`, `test_action_selector_grid.py`, `test_trainer_grid_dependencies.py` (core-level, no direct 1:1 Java test file, but core behavior worth pinning).
* `tests/chapters/ch4/test_environment_cliff.py` (mirrors `TestEnvironmentCliff`).
* `tests/chapters/ch4/test_environment_road.py` (mirrors `TestEnvironmentRoad`).
* `tests/chapters/ch4/test_environment_treasure.py` (new, no Java equivalent — see section 7).
* `tests/chapters/ch4/test_trainer_q_learning_cliff.py` (mirrors `TestTrainerQLearningCliff`).
* `tests/chapters/ch4/test_trainers_road.py` (mirrors `TestTrainersRoad` — **but see the section 7 flag about both variants actually using `AgentQLearningGrid`**; the test-writer should decide whether to preserve this literally or note/fix it, per CLAUDE.md's "do not weaken assertions" but also not silently mask a naming bug).
* `tests/chapters/ch4/test_start_state_supplier_road_x_pos1_any_lane.py` (mirrors `TestStartStateSupplierRoadXPos1AnyLane`).

## 10. Risks and ambiguities

* **`TrainerGridDependencies` is a large, stateful "god object."** Unlike chapter 3's core additions (mostly small value types/protocols), this class bundles mutable counters, a mutable experience buffer, decay schedules, and a bunch of pass-through convenience methods that both trainers call directly. A literal Python translation (mutable dataclass with methods) is the safest choice for exact behavioral parity, but it's a larger, more stateful class than anything translated so far — the chapter-converter should resist the urge to "clean up" its API surface into something more functional/immutable, since both trainers' episode loops are written against its exact mutation sequence (`reset_before_episode()` clearing the experience buffer each episode, `save_experience_for_recording` accumulating within an episode, `get_progress_measures()` consuming that buffer at episode end).
* **`StartStateGridSupplierI` vs. `StartStateSupplierGridI` duplication.** As detailed in section 4, chapter 3 skipped translating `StartStateGridSupplierI` as apparently-dead legacy duplication, but chapter 4 uses it exclusively (all 8 ch4 start-state suppliers implement it, not the ch3-used `StartStateSupplierGridI`). Since both interfaces have identical structural signatures, Python's existing `StartStateSupplierGridI` Protocol already satisfies both — recommend not adding a second Protocol, but this is worth flagging explicitly in the core-converter's notes as "Java has two identical interfaces, Python has one" (a documentation/organization inconsistency in the Java reference, per CLAUDE.md's "if documentation and Java code disagree, report the inconsistency" spirit — here it's Java-internal duplication rather than a doc/code disagreement, but the same "report, don't silently paper over" principle applies).
* **`TestTrainersRoad`'s "Sarsa" test doesn't actually use `AgentSarsaGrid`.** Flagged in section 7 — both `dependenciesQL` and `dependenciesSarsa` are built with `AgentQLearningGrid.of(...)`; only the trainer class differs. This is very likely an unintentional bug in the Java test (copy-paste from the QL setup, forgetting to swap the agent), but per CLAUDE.md the Java reference is read-only and authoritative for behavior — translate the test literally (matching what it actually does) while calling out the discrepancy, rather than silently "fixing" it to use `AgentSarsaGrid` (which would test different, unvalidated-against-Java behavior).
* **`TreasureRunnerFactory`'s dead `produceLowExpHighDefaultValue()` agent-parameters variant.** Exists in `FactoryAgentGridParametersTreasure` but is not wired into `TreasureRunnerFactory.produceDependencies()` (both trainer variants use `produceBase()`). Translate the method (it's simple, and may be exercised by a hypothetical future chapter or a direct unit test) but do not have the runner factory use it, matching Java exactly.
* **`TrainerOneStepTdQLearning.of(...)` validates; `TrainerOneStepTdSarsa.of(...)` doesn't.** Section 6 — a real Java asymmetry, translate both `.of(...)` factories exactly as-is (don't add the missing check to Sarsa, don't remove it from Q-Learning).
* **Exclusive-upper-bound random sampling (`RandUtil.getRandomIntNumber(min, max)` == `[min, max)`).** Section 6 — every ch4 start-state supplier that samples random coordinates relies on this; a literal Python translation needs `random.randint(min, max-1)`/`random.randrange(min, max)`, not `random.randint(min, max)`. Getting this wrong would silently allow an extra row/column of start states that Java never produces (e.g. Cliff's supplier would sometimes start at `y=yMax`, the row Java always excludes).
* **`CpuTimer` — likely droppable.** Section 4 — purely a logging/instrumentation concern with no RL-behavioral role; recommend simplifying away rather than translating faithfully, but flagged as a judgment call, not a hard requirement, since CLAUDE.md asks to preserve "observable runner behavior" and printed timing output is arguably part of that (low stakes either way).
* **Progress-measure recording belongs in `src/core`, breaking ch3's "no core plotting layer" precedent for this one piece.** Section 4/8 — unlike chapter 3's purely-cosmetic plotting gap, `RecorderProgressMeasures`/`ProgressMeasuresExtractorGrid` are populated *during* training (called from inside `TrainerGridDependencies.get_progress_measures()`, itself called from both trainers' episode loops) — this is training-loop infrastructure that happens to also feed plots, not plotting infrastructure. Recommend translating it into `src/core` regardless of whatever the chapter-converter decides about the *plotting* (heat-map/error-band chart) code's location.
* **`core.foundation.gadget.cond.Counter`** (verified directly): a plain mutable counter, `count` starting at 0, with a `min_count` (unused by ch4's `StepAndEpisCounter`, always 0) and `max_count`. `increase()`, `reset()` (back to 0, not `min_count`), `is_exceeded()`/`is_not_exceeded()` (`count >= max_count`), `is_below_min_count()`, `of_max_count(max)` (`Counter(0, max)`), `empty()` (`Counter(0, 0)` — note: `empty()` has `max_count=0`, so it is immediately "exceeded"/`is_not_exceeded() == False` from the start, not an unbounded counter; used in the Java `TestStartStateSupplierRoadXPos1AnyLane` test purely as a tally, never checking `is_exceeded()`, so this quirk doesn't matter there but would if `empty()` were reused as a step/episode cap). Small enough for a single frozen-free `@dataclass` with mutable fields, no separate min/max value objects needed.
* **Treasure's `reward_at_goal_pos` is a function of state, not a constant** (unlike Cliff's/Road's terminal reward, which are plain doubles or a `MeanAndStd`). `EnvironmentParametersTreasure.reward_at_goal_pos: Callable[[StateGrid], float]` needs a real callable field (e.g. a `lambda`/named function stored on the dataclass), not a float — a naive port that assumes all three scenarios' terminal reward is numeric will not compile/type-check against Treasure.
* **Animation code is explicitly out of scope** (`implem_animation`, `domain.animation`, the two `*Animation` runners) per CLAUDE.md — but the two trainers' `train(animation)` signature threads an `AnimationGridI` through the episode loop even in the *non-animated* path (via `AnimationDummy.empty()`). The Python trainers can simply drop the parameter entirely (simpler and still faithful, since `AnimationDummy` never does anything) rather than porting a no-op interface just to satisfy a signature Java only needed for its animated variants.
