# Chapter 14 Analysis (Java -> Python)

Analysis only. No Python or Java files were created or modified.

## 1. Chapter purpose

Chapter 14 (the final chapter) implements a **planning agent that plays
Pong** by combining online, rollout-based planning (a shallow, MCTS-like
"plan a few random action sequences and pick the best" planner -- not a
tree search like chapter 13, no tree structure at all) with a **fitted
"long memory"**: a radial-basis-function (RBF) network that approximates
the value of a *reduced* state (time until the ball reaches the floor,
distance between ball and paddle at that moment). The idea demonstrated:
shallow rollouts (too short to reach a terminal state) can be extended by
bootstrapping with a learned value estimate instead of always rolling out
to termination -- classic TD-style bootstrapping used to compensate for a
computationally cheap (shallow) planner.

RL concepts demonstrated: rollout planning (random action-sequence
generation + simulation + best-of-N selection, no tree reuse across
rollouts), value-function bootstrapping of a truncated rollout via a
fitted RBF network, a replay buffer + mini-batch fitting loop interleaved
with online planning/acting (very similar in spirit to fitted-value / DQN
style training, but with real-time planning as the acting policy, not a
policy/value net directly selecting actions), and a "reduced state"
representation (`StateLongPong` = `(timeHit, deltaX)`) used only by the
long memory, decoupled from the full Markovian `StatePong` the environment
and rollouts use.

`docs/chapter-14.md` is accurate against the source for everything checked
here (package layout, runners, code flow). No documentation/behavior
inconsistency found, though the doc is high-level and omits several
important numeric/ordering subtleties captured below.

## 2. Relevant Java files

### CHAPTER -- domain (generic, Pong-independent) (`chapters.ch14.domain`)

* `environment.EnvironmentI<S,A>` -- one method, `step(state, action) ->
  StepReturn<S>`. Same shape as chapter 13's environment interface
  (independent duplicate type, not reused/shared with ch13).
* `environment.StepReturn<S>` -- `(stateNew, isTerminal, isFail, reward)`.
* `environment.Experience<S,A>` -- `(state, action, reward, stateNew,
  isTerminal, isFail)`; `Experience.of(state, action, stepReturn)` builds
  it from a `StepReturn`.
* `planner.ActionSelectorI<A>` -- one method, `selectActions(depth) ->
  List<A>`. The pluggable random action-SEQUENCE generator (analogous in
  spirit to ch13's rollout policy, but here it generates a whole sequence
  up front rather than being queried step-by-step).
* `planner.ActionSequenceRoller<SI,S,A>` -- `roll(state, actions, memory)`:
  steps the environment through the whole `actions` list (breaking early
  on the first terminal step), collects each step's reward into a list,
  then **conditionally appends the long memory's value estimate of the
  final state as one more list element** if the rollout did NOT end
  terminal (`maybeAddLongMemoryValue`), then computes
  `accRewards = discountedSum(rewards, gamma)` over that (possibly
  memory-augmented) list. Returns a `RollingResult`.
  **Subtle bug/quirk worth flagging**: `nSteps(rewards.size())` is set
  **after** `maybeAddLongMemoryValue` has already (conditionally) appended
  the bootstrap value to `rewards` -- so `RollingResult.nSteps` is the
  number of real environment steps **plus one** whenever the rollout ended
  non-terminal (memory value always gets appended in that case), and equal
  to the real step count only when the rollout ended terminal. No shipped
  test or runner reads `nSteps` for anything besides diagnostics, but a
  faithful Python port should reproduce this exact off-by-one rather than
  "fixing" it, per `CLAUDE.md`'s no-literal-but-no-aggressive-redesign
  principle -- flagged again in `## 10`.
* `planner.BestRollout<A>` -- `(returnBest, actions)`. `empty()` =
  `returnBest = -Double.MAX_VALUE` (Python: `-sys.float_info.max`, not
  `-math.inf` -- matters only if some legitimate return could be
  `-inf`, which cannot happen here since rewards are finite, so
  `-math.inf` would be behaviorally equivalent, but the literal value is
  easy to get exactly right so just use `-sys.float_info.max` for
  parity). `update(rollingResult, actions)`: replaces the best only on a
  **strict** `>` comparison -- ties keep the FIRST-found rollout, not the
  latest.
* `planner.PlanningStatus<A>` -- accumulates `nRollouts`, `nRolloutsFailed`,
  `returnBest`, `actions` (best-so-far), `isSecondRolloutTry`, and a
  `CpuTimer`. `firstAction()` = `Optional` of `actions[0]` (empty if
  `actions` is empty). `isTimeExceeded(timeMaxInMs)` compares the timer's
  elapsed wall-clock milliseconds. `isAllRolloutsFailed()` =
  `nRolloutsSucceeded() == 0`, i.e. **every single rollout tried this
  planning call ended in fail** (not "the best one failed" -- ALL of
  them).
* `planner.RollingResult` -- `(accRewards, isEndTerminal, isEndFail,
  nSteps)`, the per-rollout summary consumed by `BestRollout`/
  `PlanningStatus`.
* `planner.Planner<SI,S,A>` -- **the core planning loop**, `plan(stateSupplier,
  memory)`:
  1. `doPlanningTry` with the **first-try predicate**
     (`nRollouts >= minNofIterations`, i.e. a **fixed rollout-count budget**,
     NOT time-based): loop `while (!predicate)`: get a fresh action
     sequence from `actionSelector.selectActions(maxDepth)`, roll it out
     from a **freshly re-sampled start state** (`stateProvider.get()`
     called **every rollout**, not once before the loop -- for the
     production callers `stateProvider` is a constant lambda `() -> state`
     so this doesn't matter in practice, but it is what the code actually
     does), update `BestRollout` and `PlanningStatus`.
  2. If ALL rollouts in that first try failed
     (`status.isAllRolloutsFailed()`), do a **second try** with a
     **time-based predicate** (`isTimeExceeded(maxTimeInMs)`, using a
     `CpuTimer` reset at the start of `doPlanningTry`) -- i.e. keep
     generating and rolling out random sequences until wall-clock time
     runs out, hoping to find ANY non-failing rollout, and mark
     `isSecondRolloutTry=true` on the returned status.
  3. Returns whichever status was produced (first-try status if it had
     any success, else the second-try status).
  **This two-phase count-then-time retry logic is genuine, tested
  behavior** (`TestPlannerWithAlwaysZeroMemory`'s several
  `givenXxx_whenFail` cases assert `isAllRolloutsFailed()` +
  `isSecondRolloutTry()` together) and must be preserved exactly,
  including the real-wall-clock-time semantics of the second try (a
  genuinely new core dependency, see `## 4`).

### CHAPTER -- domain/trainer (`chapters.ch14.domain.trainer`)

* `Trainer<SI,S,A>.train()` -- **the training loop**. For
  `maxEpisodes` episodes: fresh `MeasuresCombLP`, fresh random start state
  (`d.getStartState()` = `stateSupplier.get()`, a NEW random Pong state
  every episode -- there is no fixed/curriculum start state), step counter
  reset, then while step-counter not exceeded AND not terminal:
  1. `plan(s)` -- run the (training-time) planner from the current state.
  2. `step(s, planRes)` -- execute the planner's FIRST chosen action in the
     real environment.
  3. `fitMemoryFromReplayBuffer()` -- **fit BEFORE the new experience is
     added to the buffer** (see exact order below).
  4. `maybeDeleteOldExperience()` -- if buffer is full, evict one random
     old experience -- **also before adding the new one**.
  5. `addExperience(s, planRes, sr)` -- append the just-taken experience.
  6. advance `s = sr.stateNew()`, `isTerminal = sr.isTerminal()`, increase
     step counter, record `sr.reward()` into `measures`.
  This exact ordering (fit -> maybe-evict -> add, not add-then-fit) is
  load-bearing: the mini-batch used to fit this step never contains the
  experience just generated this step.
  `fitMemoryFromReplayBuffer()` calls `d.sampleMiniBatch()` +
  (conditionally, if non-empty) `d.fitLongMemory(mb)` **`nFits` times per
  training step** (`TrainerSettings.nFits`, e.g. 10 for `.forRunning()`),
  i.e. several independent mini-batch samples and fit calls per single
  environment step, not one fit per step.
* `TrainerDependencies<SI,S,A>` -- the big dependency-bundle record (settings,
  environment, state supplier, planner, long memory, replay buffer,
  mini-batch adapter, the ball-hit-floor calculator, episode/step counters,
  a `CpuTimer`). `validate()` checks `maxEpisodes > 0` and
  `maxSizeReplayBuffer > maxEpisodes * maxStepsPerEpisode` (a genuine
  precondition -- the replay buffer must be pre-sizeable to hold every
  experience the run could possibly generate; note the shipped
  `.forRunning()` settings (`maxEpisodes=500, maxStepsPerEpisode=3,
  maxSizeReplayBuffer=3000`) satisfy this only because
  `500*3=1500 < 3000`, i.e. genuinely constraining, not vacuous).
* `ReplayBuffer<SI,S,A>` -- `sampleMiniBatch()`: **samples WITH
  replacement** -- `IntStream.range(0, minSize).mapToObj(i ->
  buffer.get(getRandomIndexInBuffer()))`, where each call to
  `getRandomIndexInBuffer()` is an **independent** random draw, so the
  same buffer index (and hence the same experience) can appear more than
  once in one mini-batch. `minSize = min(buffer.size(),
  trainerSettings.sizeMiniBatch())`. **This is a different sampling scheme
  from the already-ported `TrainData.create_batch` in
  `src/core/gadget/training/train_data.py`, which samples UNIQUE indices
  WITHOUT replacement** (`random.sample`) -- do not reuse
  `TrainData.create_batch` for `ReplayBuffer.sample_mini_batch`; port the
  Java with-replacement scheme faithfully (e.g. `[buffer[random.randrange(len(buffer))]
  for _ in range(min_size)]`).
  `maybeDeleteOldExperience()`: if `isFull()` (`size() >=
  maxSizeReplayBuffer`), remove ONE random element (uniform index).
  `add(e)` appends.
* `MiniBatchAdapterI<SI,S,A>` -- one method, `adapt(experiences) ->
  TrainData`.

### CHAPTER -- domain/interfaces / domain/settings

* `interfaces.LongMemory<SI>` -- `read(state) -> double`,
  `write(state, value)` (unsupported by every shipped implementation --
  both `LongMemoryRbf` and `LongMemoryZero` throw
  `UnsupportedOperationException`, i.e. this method exists in the
  interface but is dead/unused everywhere -- safe to omit from the Python
  protocol, or keep it raising `NotImplementedError` for structural
  parity), `fit(data, nFits)`, `fit(data)` (1-arg overload = `fit(data,
  1)` for `LongMemoryRbf`; `LongMemoryZero.fit` always raises regardless
  of arity -- `LongMemoryZero` is read-only-zero, cannot be trained).
* `interfaces.ExecutorI<SI,S,A>` -- `execute(nEpisodes,
  maxStepsPerEpisode)`, `getRecorder()`.
* `interfaces.RecorderI` -- `add(measures)`, `trajectory(measureEnum) ->
  List<Double>`, `isEmpty()`.
* `interfaces.StateInterpreterI<SI,S>` -- `interpret(s) -> SI`, the
  full-state -> reduced-state mapping used to query/fit the long memory.
* `settings.TrainerSettings` -- `sizeMiniBatch, nFits, maxSizeReplayBuffer,
  maxEpisodes, maxStepsPerEpisode, gamma, isShowLogging`.
* `settings.PlanningSettings` -- `maxTimeInMs, minNofIterations, maxDepth,
  probActionChange`.
* `settings.MemorySettings` -- `learningRate, nKernelsPerDimension,
  relSigma, batchSize, nEpochs`, plus two derived-sigma helpers
  (`getSigmaTimeHit`, `getSigmaDeltaX`) that need `PongSettings`
  (`relSigma * (rangeMax - rangeMin) / (nKernelsPerDimension - 1)`,
  matching the RBF "grid of centers spanning the state range" pattern
  already used in chapter 11's `rbf_memory_factory.py`). Note
  `batchSize` is a **declared, unused field** -- no code in the shipped
  chapter ever reads `MemorySettings.batchSize()` (fitting always uses the
  whole `TrainData` passed to `LongMemoryRbf.fit`, driven instead by
  `TrainerSettings.sizeMiniBatch`/`nFits`); safe to keep for structural
  parity or drop, doesn't change behavior either way.

### CHAPTER -- implem/pong (`chapters.ch14.implem.pong`)

* `ActionPong` -- enum `left(-1), still(0), right(+1)` (paddle speed
  multiplier). `isStill()`/`isMove()`.
* `PosXy(x, y)` -- plain 2D point + `isXExceeds`/`yExceeds`/
  `xBelowOrEqual`/`xAboveOrEqual`/`yBelowOrEqual`/`yAboveOrEqual` (the
  latter four go through `MathUtil.isInLimits`, an inclusive `[lower,
  upper]` range check with a tiny `Double.MIN_VALUE` epsilon nudge on the
  boundary -- effectively a plain `>=`/`<=`, the epsilon is denormal-scale
  and irrelevant at this problem's magnitudes; a plain Python `<=`/`>=` is
  behaviorally equivalent, no need to port `isInLimits`'s epsilon
  literally).
* `VelocityXy(x, y)` -- `of(speed, angle)` = `(speed*cos(angle),
  speed*sin(angle))`, `abs()` = magnitude.
* `FiniteState` -- record of 6 booleans computed from `(posBall, posPaddle,
  settings)`: `isBallParallelPaddle` (`|deltaX| < lengthPaddle/2`),
  `isHitVert` (ball touches left/right wall, using `radiusBall/2` as the
  touch margin -- note **`halfRadiusBall = radiusBall/2`, i.e. the code
  uses HALF the ball radius as the wall-touch margin, not the full
  radius** -- preserve this exactly, it is not a typo to "fix" to the
  full radius), `isBallBottom` (`posBall.y <= halfRadiusBall`),
  `isBallHitPaddle` = `isBallBottom && isBallParallelPaddle`, `isHitHor` =
  `isBallHitPaddle || ball touches top wall`, `isBallLost` = `isBallBottom
  && !isBallParallelPaddle` (ball reached the bottom but missed the
  paddle).
* `StatePong` -- mutable-looking but used functionally: `posBall,
  velocityBall, posPaddle, headingAngle, timeStill, finiteState`.
  `newPosBall(vel, dt)`/`newXPosPaddle(action, dt)` are pure
  helpers (Euler step), NOT in-place mutators (return a new `PosXy`).
  `copy()` makes a value copy. `equals`/`hashCode` cover all 6 fields.
  `isOkPosBallAndPaddle(settings)` -- validity check (ball within
  `xMax`/`yMax`, paddle within `xMaxMinusHalfPaddle`) used only by a test.
* `PongSettings` -- `xMax, yMax, radiusBall, lengthPaddle, speedPaddleMax
  (declared, UNUSED -- no code reads it; the actual paddle speed used by
  `StatePong.newXPosPaddle` is `action.speedPaddleX` which is a fixed
  ±1/0 multiplier of `timeStep`, not scaled by `speedPaddleMax` at all --
  another vestigial/dead field, safe to keep or drop), speedBall,
  minHeadingAngleRad, timeStep, penMove, penFail, maxTime`. `xMin`/`yMin`
  are fixed constants `0.0` (not configurable). Several derived
  properties: `xMid/yMid`, `halfPaddleLength = lengthPaddle/2`,
  `halfRadiusBall = radiusBall/2` (see `FiniteState` note above),
  `xMinPlusHalfPaddle/xMaxMinusHalfPaddle` (paddle clip bounds),
  `xMinPlusHalfRadiusBall/xMaxMinusHalfRadiusBall/yMinPlusHalfRadiusBall/
  yMaxMinusHalfRadiusBall` (ball clip bounds), `maxHeadingAngleRad = pi -
  minHeadingAngleRad`, `timeMaxHitBottom()` = `yMax / (speedBall *
  sin(minHeadingAngleRad))` (worst-case -- shallowest allowed vertical
  speed -- time for the ball to fall the full height, used to size the
  long-memory's `timeHit` axis), `timeMinHitBottom()` = `0`,
  `timeMaxHitSpace(nk)`/`deltaXSpace(nk)` -- `nk`-point linspaces over
  `[0, timeMaxHitBottom()]` / `[0, xMax()]` (used to lay out the RBF
  kernel grid -- `np.linspace(0, ..., nk)` is the direct Python
  equivalent, including the `nk==1` edge case returning just `[0]` handled
  by `linspace`'s own semantics).
* `EnvironmentPong.step(state, action)` -- **the physics step, exact
  order matters**:
  1. `newPosPaddle0 = state.newXPosPaddle(action, timeStep)`, then clip
     x to `[halfPaddleLength, xMaxMinusHalfPaddle]` -> `newPosPaddle`.
  2. `fsBefore = FiniteState.of(state.posBall, newPosPaddle, settings)`
     -- **wall/paddle-hit check uses the OLD (pre-step) ball position
     together with the NEW (already-moved) paddle position** -- this
     determines whether/how the ball's heading reflects THIS step.
  3. `newPsi = newPsi(state, fsBefore)`: no hit -> unchanged (wrapped);
     hit both vert+horiz (corner) -> `psi + pi`; hit vert only -> `pi -
     psi`; hit horiz only (incl. paddle hit) -> `-psi`. All wrapped to
     `(-pi, pi]` via `wrapToPi`.
  4. `newVelBall = VelocityXy.of(speedBall, newPsi)` (speed magnitude is
     a CONSTANT `settings.speedBall`, only direction changes -- the ball
     never speeds up or slows down).
  5. `newPosBall = state.newPosBall(newVelBall, timeStep)`, then clip
     x/y to the ball bounds.
  6. `fsAfter = FiniteState.of(newPosBall, newPaddlePos, settings)` --
     the FINAL finite state, using the NEW ball position.
  7. `newTimeStill = calculateNewTimeStill(state, action, fsAfter)`:
     `0` if `fsAfter.isBallHitPaddle() || action.isMove()`, else
     `state.timeStill + timeStep` (paddle-idle-time resets on either a
     paddle hit OR any paddle movement, accumulates only while both
     idle and no hit).
  8. `isFail = fsAfter.isBallLost()`; `isTerminal = isFail` (episode ends
     **only** on a miss -- there is no separate "success" terminal
     condition, no step limit inside the environment itself, no win
     condition -- termination is driven entirely by the outer step-count
     cap in `Trainer`/`ExecutorPong`).
  9. `reward = calculateReward(state, action, fsAfter, isFail)`:
     `+= state.timeStill()` (the **PRE-step** `timeStill`, i.e. "how long
     you patiently waited before this successful hit") **if**
     `fsAfter.isBallHitPaddle()`; `+= penMove` **if** `action.isMove()`;
     `+= penFail` **if** `isFail`. All three terms are additive and
     independent (a move that also happens to hit the paddle gets both
     the wait-bonus and the move-penalty; per the shipped settings a hit
     can never simultaneously be a fail since `isBallHitPaddle` and
     `isBallLost` are mutually exclusive by construction in
     `FiniteState`).
  **Preserve this exact ordering** -- in particular, step 2's use of the
  OLD ball position with the NEW paddle position (not the new ball
  position, not the old paddle position) for the reflection decision, and
  step 9's use of the OLD (pre-step) `timeStill` for the reward.
* `ActionSelectorPong.selectActions(depth)` -- generates one random action
  SEQUENCE of length `depth`:
  1. `getPossibleActions()`: shuffle the 3 actions, take the first 2,
     reject-and-reshuffle while both `left` and `right` are among those 2
     (i.e. the 2-action working set is always `{still, left}`,
     `{still, right}`, or `{left, right}` is explicitly excluded -- so
     every rollout's action set is drawn from at most `{still,
     one-of-left/right}`, never both directions at once).
  2. **Java quirk, preserve verbatim**:
     `getActionPongList`'s first action is chosen via
     `selectedItems.get(RandUtil.getRandomIntNumber(0, N_ACTIONS - 1))`
     with `N_ACTIONS=2`, i.e. `RandUtil.getRandomIntNumber(0, 1)` ---
     Java's `getRandomIntNumber(min, maxExclusive)` returns
     `(int)(Math.random()*(maxExclusive-min)+min)`, so with
     `maxExclusive=1` this **always evaluates to `0`** (`Math.random()` is
     in `[0,1)`, multiplied by `1` is still in `[0,1)`, truncated to `int`
     is always `0`). **The "randomly pick the first action of the
     sequence" is dead code in practice -- the first action of every
     generated sequence is always `selectedItems.get(0)`** (whichever of
     the 2 shuffled candidates happened to land first). No shipped test
     (`TestActionSelectorPong`) asserts anything that would distinguish
     this from genuine randomness, so it is easy to silently "fix" during
     translation -- **do not**; reproduce the exact
     `getRandomIntNumber(0, 1)`-always-zero behavior (e.g. literally index
     `[0]`, or reimplement the same off-by-one if a `rand_util`-style
     helper is added) unless the team explicitly decides to treat this as
     a bug to fix, since fixing it would measurably change which actions
     rollouts start with. Flagged again in `## 10`.
  3. For each subsequent position (`depth - 1` more), with probability
     `probChange` switch to the OTHER of the 2 candidate actions
     (`getDifferentItem`), else repeat the current action -- i.e. rollout
     action sequences are runs of the same action with occasional
     switches, not i.i.d. random per step (this matches the "avoid
     jittery/oscillating rollouts" heuristic in the class comment).
* `ExecutorPong<SI,S,A>.execute(nTrials, maxStepsPerEpisode)` --
  evaluation-only loop (no fitting, no replay buffer, no memory writes):
  for each trial, fresh random start state, then while steps remain and
  not terminal: `planner.plan(...)` (a **planner passed in as a
  constructor argument, independent of `dependencies.planner()`** -- see
  `## 3`), take the planner's first action via `dependencies.step(...)`,
  record the reward, optionally stream a `PongGraphicsDTO` snapshot to the
  (out-of-scope) animation server and sleep `server.getSleepTimeMs()`
  between steps.

### CHAPTER -- implem/pong_memory (`chapters.ch14.implem.pong_memory`)

* `LongMemoryRbf` -- wraps `core.nextlevelrl.radial_basis.RbfNetwork`
  (already ported to `src/core/nextlevelrl/radial_basis/rbf_network.py`
  and used the same way by chapter 11's `RbfMemoryFactory`). `read(state)`
  = `memory.outPut(StateAdapterPong.asInputArr(state))`. `fit(data,
  nFits)` = `memory.fit(data, memorySettings.nEpochs())` (**note: the
  `nFits` PARAMETER passed in is ignored -- the actual epoch count always
  comes from `memorySettings.nEpochs()`**, which is `1` in both shipped
  `MemorySettings` presets; this is another quirk worth flagging: the
  2-arg `fit(data, nFits)` overload's `nFits` argument is dead, only the
  1-arg `fit(data)` -> `memory.fit(data, 1)` is actually called anywhere
  in the shipped chapter, per `Trainer.fitLongMemory` -> `longMemory.fit(trainingData)`
  -- the 2-arg overload exists on the interface but no production call
  site uses it). `write` unsupported (raises). The kernel grid is built
  by `createMemoryManyCenters`: an `nk x nk` grid of kernels over
  `(timeHit, deltaX)`, with per-dimension gammas derived from
  `MemorySettings.getSigmaTimeHit/getSigmaDeltaX` (same "regular grid +
  per-axis sigma -> gamma" pattern as `src/chapters/ch11/factory/
  rbf_memory_factory.py`, directly reusable as a style template).
* `LongMemoryZero` -- `read` always `0`; `write`/both `fit` overloads
  always raise `UnsupportedOperationException`. Used wherever a
  no-training-signal placeholder memory is needed (tests, and
  conceptually the "before training" baseline, though
  `RunnerShallowPlannerFittedMemory` actually uses the SAME
  `LongMemoryRbf` instance before and after training, relying on its
  freshly-initialized (all-zero) weights to BE zero-valued initially,
  rather than swapping in a `LongMemoryZero` -- see `## 3`).
* `StateInterpreterPong<SI,S>` -- `interpret(statePong) ->
  StateAdapterPong.stateLong(timeHitCalculator, statePong)`, i.e. the
  full-state -> reduced-state mapping used by `ActionSequenceRoller`
  (via `StateInterpreterI`) to query the long memory during rollouts.
* `StateAdapterPong` -- `stateLong(timeHitCalculator, state)`:
  `hitRes = timeHitCalculator.calculate(state.copy())`; `deltaX =
  |hitRes.xBall() - state.posPaddle().x()|` (**absolute value** -- the
  reduced state's `deltaX` is always non-negative, direction-agnostic);
  `StateLongPong.of(hitRes.timeHit(), deltaX)`. `asInput`/`asInputArr` ->
  `[timeHit, deltaX]` (list / array, same order both times: `timeHit`
  first, `deltaX` second -- matches the `MemorySettings.getSigmaTimeHit`/
  `getSigmaDeltaX` and `N_DIM=2` ordering used when building the RBF grid,
  and the plot axes in `RunnerShallowPlannerFittedMemory.showMemory` --
  preserve this exact `(timeHit, deltaX)` ordering throughout, do not
  swap it, since the fitted network's 2 input dimensions are
  order-sensitive).
* `MiniBatchAdapterPong.adapt(experiences) -> TrainData` -- for each
  experience: `sl = stateLong(state)`, `slNew = stateLong(stateNew)`,
  `value = isTerminal ? reward : reward + gamma * longMemory.read(slNew)`
  (a **1-step TD target**, bootstrapped off the CURRENT long-memory's
  read of the NEXT reduced state -- classic semi-gradient TD(0) target
  construction, note this makes fitting non-stationary since the target
  itself depends on the memory being fitted), input = `asInput(sl)`
  (the reduced state derived from the OLD `state`, not `stateNew`).
  **A fresh `BallHitFloorCalculator` is constructed once per `adapt()`
  call** (`BallHitFloorCalculator.of(environment, settings)`, stateless
  besides its `environment`/`settings` refs, so this is cheap and has no
  behavioral consequence besides being slightly wasteful -- safe to
  either reconstruct per call or reuse a shared instance in Python, both
  are equivalent since the calculator carries no mutable state).
* `BallHitFloorCalculator.calculate(state)` -- **simulates forward with
  the `still` action repeatedly** (`environment.step(s, ActionPong.still)`
  in a loop) until `FiniteState.isBallBottom()` becomes true on the
  resulting state, accumulating `time += timeStep` each iteration; raises
  `IllegalStateException` if `time > settings.maxTime()` (a genuine
  safety guard against infinite loops -- should raise in Python too, e.g.
  `RuntimeError`/`ValueError`). Returns `BallHitFloorResult(timeHit,
  xBall)` where `xBall` is the ball's x-position at the moment it reaches
  the bottom (**not necessarily where the paddle is** -- the paddle is
  irrelevant to this calculation, it purely simulates ball physics with a
  stationary paddle; note stepping with the paddle held `still` still
  clips/reflects off walls normally, since `EnvironmentPong.step` doesn't
  special-case a "paddle irrelevant" mode -- it just happens that a
  `still` paddle never triggers a paddle-hit-driven horizontal reflection
  unless the ball's y actually reaches the bottom near where that fixed
  paddle sits, in which case the loop would in fact terminate on that
  hit's `isBallBottom` check too, since `isBallBottom` doesn't care
  whether the hit was a paddle-hit or a miss -- both trigger it
  identically, this calculator only cares about the ball's y-position
  reaching the bottom, regardless of whether that specific hit would
  count as a "miss" for reward purposes). This is a **repeated,
  self-contained forward-simulation subroutine**, distinct from the
  planner's rollouts -- it exists purely to compute the reduced state
  features, and is called BOTH during planning-time state interpretation
  (via `StateInterpreterPong`) and during mini-batch adaptation (via
  `MiniBatchAdapterPong`) and during the memory heat-map's grid layout
  indirectly (via `PongSettings.timeMaxHitBottom()`, a closed-form worst
  case, not this simulator).
* `BallHitFloorResult(timeHit, xBall)`.

### FACTORY (`chapters.ch14.factory`)

* `FactoryPongSettings.create()` -- the ONE fixed Pong physics
  configuration used everywhere (test and running alike, no `.forTest()`/
  `.forRunning()` split for the environment itself): `xMax=1, yMax=1,
  radiusBall=0.01, lengthPaddle=0.2, speedPaddleMax=1 (unused, see
  above), speedBall=1, minHeadingAngleRad=pi/4 (45deg), timeStep=0.1,
  penMove=-1, penFail=-100, maxTime=100`.
* `FactoryPlanningSettings` -- `.forTest()`: `maxTimeInMs=100,
  minNofIterations=100, maxDepth=15, probActionChange=0.3`. `.forRunning()`:
  `maxTimeInMs=10 (!), minNofIterations=100, maxDepth=10,
  probActionChange=0.3` -- **the training-time planner gets a much
  shorter fallback time budget (10ms vs 100ms) and a shallower base depth
  (10 vs 15) than the test-only config**. `.forExecutor(maxDepth)` =
  `forTest().withMaxDepth(maxDepth)` -- always derived from `forTest()`
  (100ms budget, NOT `forRunning()`'s 10ms), only `maxDepth` overridden.
* `FactoryTrainerSettings` -- `.forTest()`: `sizeMiniBatch=10, nFits=1,
  maxSizeReplayBuffer=1000, maxEpisodes=1000, maxStepsPerEpisode=100,
  gamma=1.0, isShowLogging=false`. `.forTestLongMemFit()`:
  `sizeMiniBatch=50, nFits=10, maxSizeReplayBuffer=1000, maxEpisodes=300,
  maxStepsPerEpisode=3, gamma=1.0`. `.forRunning()`: `sizeMiniBatch=50,
  nFits=10, maxSizeReplayBuffer=3000, maxEpisodes=500,
  maxStepsPerEpisode=3, gamma=1.0`. Note **`gamma=1.0` in every shipped
  preset** -- no actual discounting happens anywhere in the shipped
  chapter's training or rollouts (the `discounted_sum`/TD-target `gamma`
  multiplications are present in the code but numerically inert at
  `gamma=1`); still wire `gamma` through generically (do not hard-code
  `1.0`), since it is a real, exposed parameter.
* `FactoryMemorySettings` -- `.forTest()`: `learningRate=0.1,
  nKernelsPerDimension=15, relSigma=0.75, batchSize=10 (unused), nEpochs=1`.
  `.forRunning()` = `forTest()` with `learningRate=0.5,
  nKernelsPerDimension=10` overridden (higher LR, coarser/fewer kernels
  for the actual run).
* `FactoryPlanner` -- `.of(planningSettings, calculator, trainerSettings)`:
  builds a fresh `EnvironmentPong`/`StateInterpreterPong`/
  `ActionSequenceRoller`/`ActionSelectorPong` and wires them into
  `Planner.create(...)`. `.forTest(calculator, trainerSettings)` =
  `.of(FactoryPlanningSettings.forTest(), ...)`. `.forExecutor(maxDepth,
  calculator, trainerSettings)` = `.of(FactoryPlanningSettings.forExecutor(maxDepth), ...)`.
  **Every call constructs its OWN fresh `EnvironmentPong` internally**
  (`FactoryPongSettings.create()` called again inside `FactoryPlanner`,
  independent of whatever `EnvironmentPong` `FactoryDependencies` built) --
  harmless since `EnvironmentPong` is purely a stateless function of
  `PongSettings` (same settings singleton values every time), but worth
  noting there are multiple distinct `EnvironmentPong` instances alive
  during a run of `RunnerShallowPlannerFittedMemory`, not one shared
  instance.
* `FactoryStatePong` -- `random()`: genuinely random starting state
  (`isHeadNorth` 50/50, heading angle magnitude uniform in
  `[minHeadingAngleRad, maxHeadingAngleRad]` then sign-flipped per
  `isHeadNorth`, ball x/y uniform within the clipped ball bounds, paddle x
  uniform in `[0, xMax]` -- **note the paddle start x is NOT clipped to
  the paddle's own half-length bounds here**, unlike the ball; it is only
  clipped on the first `step()` call inside `EnvironmentPong`), `timeStill=0`.
  Several fixed named states used only by tests
  (`willFail`, `midMidSouth`, `midMidNorth`, `doomed`,
  `stateBallXMaxPaddleMid_HeadSouth(y)`) -- reproduce these as-is if/when
  tests need them (only `random()` is used by the production
  `FactoryDependencies` stateSupplier).
* `FactoryDependencies.forTest(trainerSettings)` / `.forRunning()` --
  assemble the full `TrainerDependencies`: `.forTest` takes an explicit
  `trainerSettings` but ALWAYS uses `FactoryPlanningSettings.forTest()`
  and `FactoryMemorySettings.forTest()` regardless of which
  `trainerSettings` preset is passed (i.e. only `trainerSettings` varies
  across `.forTest` callers in the test suite, planning/memory settings
  are fixed at "test" level); `.forRunning()` uses `.forRunning()` for
  ALL of trainer/planning/memory settings uniformly. `produce(settings)`
  wires: `stateFactory.random` as the state supplier, one shared
  `EnvironmentPong`, one shared `BallHitFloorCalculator`, the training-time
  `planner` (via `FactoryPlanner.of(planningSettings, calculator,
  trainerSettings)` -- this is the planner used INSIDE `Trainer.train()`,
  distinct from the executor's shallow planner, see `## 3`), one shared
  `LongMemoryRbf`, one `MiniBatchAdapterPong`, a fresh `ReplayBuffer`, step/episode
  `Counter`s sized from `trainerSettings`, an empty `CpuTimer`.
* `FactoryPlotData.getGridData(memory, length, settings)` -- builds a
  `length x length` grid of `memory.read(...)` values over `(deltaX,
  timeHit)` axes (`xData = linspace(0, xMax, length)` = deltaX axis,
  `yData = linspace(0, timeMaxHitBottom, length)` = timeHit axis), with
  `data[yi][xi] = memory.read(StateLongPong.of(timeHit=yData[yi],
  deltaX=xData[xi]))` -- **row index = timeHit, column index = deltaX**
  (Java's `double[row][col]` convention), matching the heat-map plot's
  axes (`x-axis label "deltaX"`, `y-axis label "timeHit (s)"` in the
  runner). `getXData`/`getYData` are the two linspaces individually
  (also used directly by the runner to pass to the chart creator).

### PLOTTING (`chapters.ch14.plotting`)

* `MeasuresCombLP` -- per-episode accumulator: `rewardAccumulator`
  (running sum) + `stepCounter` (running count). `addReward(r)` adds to
  both. `sumRewards()`, `count()`/`countAsDouble()`.
* `MeasuresCombLPEnum` -- `SUM_REWARDS` ("Return", maps to
  `sumRewards()`), `N_STEPS` ("N. steps", maps to `countAsDouble()`) --
  the 2 measures plotted per training/execution run.
* `Recorder` -- a plain list of `MeasuresCombLP`, one per completed
  episode/trial. `trajectory(measureEnum)` maps the enum's extractor
  function over the whole list, i.e. one scalar value (return or step
  count) per episode, in episode order.
* `RecorderPlotter.plotAndSave(measures)` -- for each requested measure:
  `yData = recorder.trajectory(measure)`, `xData = 0, 1, 2, ...,
  len(yData)-1` (plain episode/trial INDEX, not any other unit),
  rendered as a **stair-step** chart (`StairDataGenerator.generateWithEndStep`,
  each point held flat until the next x -- i.e. a step plot, `where="post"`
  in matplotlib terms), title blank, x-axis label `"Trial"`, y-axis label
  = the measure's description ("Return" / "N. steps"), no legend, black
  line, no markers. Saved as `{measure}{fileNameAddOn}.png` under the
  chapter's configured pictures path.

### RUNNERS (`src/run/java/ch14`)

See `## 3`.

### PONG ANIMATION (`chapters.ch14.pong_animation`) -- out of scope

`PongGraphicsServer`/`PongGraphicsViewer`/`PongPanel`/
`PongPanelsContentSetter`/`PongFrameCreator`/`PanelProperties`/
`PongGraphicsDTO` (~360 lines total) -- a live Swing client/server pair
streaming per-step Pong frames over a socket to a separate viewer process
(`RunnerPongViewer`), so a human can watch the planner play in real time.
Per `CLAUDE.md` ("Animations are not required") and the established
pattern from every prior chapter with animation code (4, 6, 10, 11, 12,
13 -- none got a Python animation port), **do not translate**
`pong_animation` or `RunnerPongViewer`. The main runner
(`RunnerShallowPlannerFittedMemory`) should be ported with the
`server`/animation-streaming call sites simply omitted (its own doc
comment already says "Skip animation by comment line with server=..." --
in Python this becomes "there is no server parameter at all", matching
the pattern chapter 13's analysis used for `Searcher.search(root)`
losing its animation overload entirely).

### TEST (`src/test/java/chapters/ch14`)

See `## 7`.

## 3. Runnable examples

* **`RunnerShallowPlannerFittedMemory`** (`src/run/java/ch14`) -- **the
  main and only substantive example**. Sequence:
  1. `dependencies = FactoryDependencies.forRunning()` (builds the
     training-time planner with `FactoryPlanningSettings.forRunning()`
     (maxDepth=10, 10ms retry budget), plus a fresh `LongMemoryRbf` whose
     RBF weights start at (effectively) zero -- `Weights.all_with_value`
     with a `0.0` supplier per the Python `RbfNetwork.of` -- so reads
     against the untrained memory are all `0`, achieving the same effect
     as an explicit `LongMemoryZero` WITHOUT actually swapping memory
     implementations).
  2. `runExecutorWithAnimation(dependencies, "execution_empty_memory")`:
     builds a SEPARATE, SHALLOW planner via `FactoryPlanner.forExecutor(
     DEPTH_EXECUTOR=3, dependencies.timeToHitCalculator(),
     dependencies.trainerSettings())` (maxDepth=3, based on
     `forTest()`'s 100ms retry budget -- **not** the training planner's
     10-deep/10ms config), runs `ExecutorPong.execute(N_TRIALS=10,
     MAX_STEPS_PER_TRIAL=200)` with this shallow planner against the
     STILL-UNTRAINED long memory, plots the resulting `Recorder`
     (N_STEPS + SUM_REWARDS stair charts, filename suffix
     `execution_empty_memory`).
  3. `trainer.train()` -- trains `dependencies.longMemory()` in place
     using the DEEPER (`maxDepth=10`) training-time planner embedded in
     `dependencies.planner()`, per the `Trainer.train()` loop in `## 2`.
  4. `showMemory(dependencies.longMemory())` -- plots the now-fitted
     memory as a heat map (`FactoryPlotData.getGridData`, 100x100
     resolution, saved as `long_memory.png`, axes "deltaX" (x) / "timeHit
     (s)" (y), title "Memory values").
  5. `runExecutorWithAnimation(dependencies, "execution_fitted_memory")`
     -- rebuilds ANOTHER fresh shallow (depth-3) planner (same factory
     call as step 2) and re-runs the same evaluation protocol, now
     against the FITTED memory, plotting to `execution_fitted_memory`
     suffixed files. The point of the whole example: compare the
     shallow-planner-only run (step 2, no value bootstrap signal) against
     the same shallow planner AFTER the long memory has learned to
     extend those short rollouts (step 5) -- the fitted-memory run should
     perform noticeably better/more stably despite using the identical
     (shallow, depth-3) planner both times.
  **Two structurally different planners are in play, and this
  distinction is central to the chapter's point**: (a) the deeper
  (`maxDepth=10`) training-time planner embedded in
  `TrainerDependencies.planner()`, used only inside `Trainer.train()` to
  generate the experience the memory is fitted from; (b) a much shallower
  (`maxDepth=3`) "executor" planner, freshly constructed for each
  evaluation run via `FactoryPlanner.forExecutor`, used only for the
  before/after demonstration runs. Do not collapse these into one shared
  planner instance in the Python port.
  Console-only timing logs (`trainer.timeInSecondsAsString()`) --
  reasonable to keep as plain prints in the Python runner, no core
  timing module needed beyond whatever `CpuTimer` port is added for the
  planner's second-try logic (see `## 4`).
* **`RunnerPongViewer`** -- companion Swing viewer process, connects to
  the above runner's animation server over a socket. **Out of scope**
  (`## 2`).

## 4. Required core dependencies

### Already translated in Python (`src/core`), directly reusable

* `core/nextlevelrl/radial_basis/{kernel,kernels,rbf_network,activations,
  weight_updater,td_error_clipper}.py` -- **the RBF network machinery
  chapter 14 needs is already fully ported** (added for chapters 9/11).
  `LongMemoryRbf`'s `read`/`fit` map directly onto `RbfNetwork.out_put`/
  `RbfNetwork.fit`, and the "regular grid of kernels + per-axis sigma ->
  gamma" construction pattern already exists as a template in
  `src/chapters/ch11/factory/rbf_memory_factory.py`.
* `src/core/gadget/training/train_data.py` (`TrainData`) -- reusable as
  the `MiniBatchAdapterPong.adapt` return type / `LongMemoryRbf.fit`
  input, exactly as chapter 11 already uses it. **Caution**: do NOT reuse
  `TrainData.create_batch` for `ReplayBuffer.sample_mini_batch` -- they
  sample differently (without- vs with-replacement, see `## 2`'s
  `ReplayBuffer` entry); `ReplayBuffer` needs its own small
  with-replacement sampling method.
* `src/core/gadget/cond/counter.py` (`Counter`) -- matches
  `core.foundation.gadget.cond.Counter` exactly (`of_max_count`,
  `is_not_exceeded`, `increase`, `reset`), directly reusable for
  `Trainer`'s/`ExecutorPong`'s episode and step counters.
* `src/core/util/math_util.py` -- `clip` matches `MathUtil.clip` exactly
  (used by `EnvironmentPong`'s ball/paddle clipping); `discounted_sum`
  matches `MyRewardListUtils.discountedSum`/`ActionSequenceRoller`'s use
  exactly (0-indexed discounted dot product) -- reusable, do not
  re-implement inline. `is_equal_doubles` exists but this chapter's Java
  source does not actually call `MathUtil.isEqualDoubles` anywhere
  (unlike chapter 13) -- not needed here specifically, but no harm if
  incidentally used for a float-comparison test assertion.
* Python's built-in `random` module -- no dedicated `RandUtil` port
  exists anywhere in `src/core` (confirmed again for this chapter, same
  established "no seeding, no core RNG wrapper" pattern as every prior
  chapter). Use `random.random()`, `random.uniform(a, b)`,
  `random.shuffle(...)`, `random.randrange(...)` directly in
  `FactoryStatePong.random`, `ActionSelectorPong`, and `ReplayBuffer`.
  **Exception**: `ActionSelectorPong`'s "randomly" chosen first action
  must NOT be translated as a genuine random pick -- see the
  `getRandomIntNumber(0, N_ACTIONS-1)`-always-zero quirk in `## 2`, which
  needs to be reproduced as effectively `selected_items[0]`, not
  `random.choice(selected_items)`.

### Missing / needs a small new-core addition

* **`core.foundation.gadget.timer.CpuTimer`** -- **genuinely needed this
  time**, unlike chapters 12/13 where it was log-only. `Planner`'s
  two-phase retry logic (`## 2`) uses real wall-clock elapsed time
  (`isTimeExceeded(maxTimeInMs)`) as an actual STOPPING CONDITION for the
  second planning try, not just a diagnostic print -- this is
  load-bearing, observable behavior (how many rollouts the second try
  gets through depends on real elapsed time). Recommend a small
  `src/core/gadget/timer/cpu_timer.py` mirroring the Java class:
  `reset()` (records `time.perf_counter()`), `is_time_exceeded(budget_ms)`
  (not actually called by this chapter, but trivial to include for
  parity), `absolute_progress_in_millis()`, `time_in_seconds_as_string()`.
  Map `core.foundation.gadget.timer` -> `src/core/gadget/timer`, parallel
  to the existing `core.foundation.gadget.cond` -> `src/core/gadget/cond`
  mapping already in place for `Counter`.
* **`core.foundation.gadget.math.Accumulator`** -- trivial running-sum
  wrapper (`add`, `value`, `reset`), used by `MeasuresCombLP`. No Python
  port exists yet in `src/core/gadget/math/` (that directory currently
  holds `bucket_finder.py`, `logarithmic_decay.py`, `mean_and_std.py`,
  `moving_average.py`, `scaler_linear.py`, `softmax.py` -- no
  `accumulator.py`). Small enough to either add as
  `src/core/gadget/math/accumulator.py` (parallel Java-package mapping,
  consistent with `CLAUDE.md`'s core-dependency guidance) OR fold directly
  into a chapter-local `MeasuresCombLP` dataclass using a plain `float`
  field with an `add_reward` method (arguably more idiomatic Python,
  since `Accumulator` itself has zero behavior beyond "a mutable float
  wrapped in a class" -- Java needs this because primitives aren't
  mutable by reference, Python doesn't). Recommend the chapter-local
  dataclass approach per `CLAUDE.md`'s anti-boilerplate guidance, since no
  other Python chapter has needed a standalone `Accumulator` so far and
  this one use site doesn't justify a new shared core module by itself --
  but flag this as a judgment call for `core-converter`/`chapter-converter`
  to decide.
* Java-only, no Python equivalent needed (established pattern from prior
  chapters): `core.foundation.util.collections.{ArrayCreatorUtil,
  ListCreatorUtil}` (`createArrayFromStartAndEnd`,
  `createFromStartToEndWithNofItems`, etc.) -- all are linspace-style
  helpers; use `numpy.linspace(start, end, n)` directly wherever Java
  builds a fixed-length range (`PongSettings.timeMaxHitSpace/deltaXSpace`,
  `FactoryPlotData.getXData/getYData`), no port needed.
  `core.foundation.util.collections.List2ArrayConverterUtil` -- trivial
  list/array conversion, irrelevant in Python (lists ARE the array type
  used throughout `TrainData`/`RbfNetwork` already). `core.foundation
  .util.unit_converter.UnitConverterUtil` (radians<->degrees, used only
  by `StatePong.toString()` and a couple of Java tests) -- use
  `math.degrees`/`math.radians` inline, no port needed.
  `core.foundation.util.formatting.NumberFormatterUtil` -- display-only
  rounding for `toString()`, not needed (Python f-strings/`round()`
  suffice if any `__repr__` wants it). `core.foundation.util.cond
  .ConditionalsUtil.executeIfTrue` -- inline as a plain Python `if`, used
  in `Planner.maybeLog`, `ActionSequenceRoller.maybeAddLongMemoryValue`,
  `Trainer.fitMemoryFromReplayBuffer`. `core.foundation.config.*`
  (`ConfigFactory`, `PathAndFile`, `PlotConfig`, `AnimationConfig`) and
  `core.plotting_core.*` (`ChartSaver`, `StairDataGenerator`,
  `HeatMapChartCreator`, `PlotSettings`) -- per the pattern established
  since chapter 8/10/11/12/13, Python runners/plotters use
  `matplotlib.pyplot` directly (`ax.step(..., where="post")` for the
  stair-step recorder plots, `ax.pcolormesh(...)` for the memory heat map
  -- `src/chapters/ch11/plotting/heat_maps_agent_plotter.py` and
  `src/chapters/ch8/plotting/agent_parking_memory_heat_map_plotter.py`
  are directly reusable style templates for the latter) with
  `fig.savefig(...)`/`plt.show()` and a plain local output path, instead
  of a config/path-resolution layer. `core.foundation.gadget.timer
  .CpuTimer` for `ExecutorPong`'s per-step animation sleep
  (`server.getSleepTimeMs()`) is irrelevant since the animation itself is
  out of scope. `core.animation`/`pong_animation` -- out of scope, `## 2`.

## 5. Architecture / dependency flow

```
run (RunnerShallowPlannerFittedMemory)
  -> factory.FactoryDependencies.forRunning()
     -> factory.FactoryPongSettings, FactoryTrainerSettings, FactoryPlanningSettings, FactoryMemorySettings
     -> factory.FactoryStatePong (random start-state supplier)
     -> factory.FactoryPlanner.of(...)  [training-time planner, maxDepth=10]
        -> domain.planner.Planner
           -> domain.planner.ActionSelectorI  (implem.pong.ActionSelectorPong)
           -> domain.planner.ActionSequenceRoller
              -> domain.environment.EnvironmentI  (implem.pong.EnvironmentPong)
              -> domain.interfaces.StateInterpreterI  (implem.pong_memory.StateInterpreterPong)
                 -> implem.pong_memory.BallHitFloorCalculator
              -> core.learningutils / discounted_sum
     -> implem.pong_memory.LongMemoryRbf
        -> core.nextlevelrl.radial_basis.RbfNetwork
     -> implem.pong_memory.MiniBatchAdapterPong
     -> domain.trainer.ReplayBuffer
  -> domain.trainer.Trainer.train()
     loop maxEpisodes:
       loop maxStepsPerEpisode (until terminal):
         plan (Planner.plan)   -> step (EnvironmentPong.step)
         -> fit long memory from replay-buffer mini-batch (nFits times)
         -> maybe evict old experience -> add new experience
     -> plotting.Recorder  (per-episode N_STEPS / SUM_REWARDS)
  -> factory.FactoryPlanner.forExecutor(maxDepth=3, ...)  [shallow "demo" planner]
  -> implem.pong.ExecutorPong.execute(...)   (run BEFORE and AFTER training)
     -> plotting.RecorderPlotter  (stair charts, before/after suffixes)
  -> factory.FactoryPlotData.getGridData(longMemory, ...)
     -> matplotlib heat map ("long_memory.png")
```

## 6. Behavior that must be preserved

* **State vs. next state**: `Experience`/`StepReturn` follow the same
  `state`/`stateNew` convention as chapter 13 -- `state` is where the
  action was taken FROM, `stateNew` is the post-transition result.
  `MiniBatchAdapterPong` derives its TD target's bootstrap term from
  `stateNew` (via `slNew`) and its input features from `state` (via
  `sl`) -- do not swap these.
* **Reward timing -- uses PRE-step data**: `EnvironmentPong`'s reward
  computation reads `state.timeStill()` (the OLD state's accumulated
  idle time), not the new state's, when awarding the "waited a while
  before the hit" bonus -- confirmed by the Java test
  `reward_UsesPreStepTimeStill_OnHit`/`rewardUsesPreHitTstill`. This is
  the single most important reward-timing detail in this chapter's
  environment.
* **Physics step ordering** (`EnvironmentPong.step`, full order in `## 2`):
  paddle moves and clips FIRST; the wall/paddle-hit check that decides
  ball reflection (`fsBefore`) uses the OLD ball position with the NEW
  paddle position; the ball then moves using the resulting reflected (or
  unchanged) heading; a SECOND finite-state computation (`fsAfter`) using
  the NEW ball position determines the actual terminal/fail/reward
  outcome. Do not conflate `fsBefore` and `fsAfter` or compute either
  against the wrong position pair.
* **Ball speed is constant**: only heading angle changes on
  reflection/step; `speedBall` never varies. Paddle idle-time (`timeStill`)
  resets to 0 on either a paddle hit OR any paddle movement, and only
  accumulates while BOTH idle and no hit.
* **Wall/paddle touch margin uses HALF the ball radius**
  (`halfRadiusBall = radiusBall / 2`), not the full radius -- preserve
  exactly, this affects exactly when `isHitVert`/`isBallBottom` trigger.
* **Planner's two-phase retry is genuinely rollout-count-then-time
  based, not purely count-based**: first try runs until
  `minNofIterations` rollouts have been attempted (regardless of how long
  that takes); only if EVERY rollout in that first try failed does a
  second, wall-clock-time-bounded try begin. `isAllRolloutsFailed()` means
  ALL rollouts failed, not just the best one. `BestRollout` updates only
  on a strict `>` (ties favor the earlier rollout).
* **`ActionSequenceRoller`'s bootstrap-value append and the resulting
  `nSteps` off-by-one** (`## 2`): the long-memory value estimate is
  appended to the rewards list (and hence enters the discounted-sum
  return, and is counted in `nSteps`) if and only if the rollout did NOT
  end terminal. `nSteps` therefore over-counts by exactly 1 whenever a
  bootstrap value was added -- preserve this exact (mildly surprising)
  behavior rather than "fixing" `nSteps` to only count real steps, unless
  the team explicitly decides otherwise (flagged again in `## 10`).
* **`ActionSelectorPong`'s always-index-0 "random" first action**
  (`## 2`) -- the Java `getRandomIntNumber(0, N_ACTIONS-1)` call always
  evaluates to `0` given `N_ACTIONS=2`, so every generated action
  sequence deterministically starts with `selectedItems[0]`, never
  `selectedItems[1]`, despite the code's apparent intent to randomize
  the starting action. Reproduce this exact (likely unintended)
  determinism rather than genuinely randomizing the first action, unless
  the team explicitly opts to treat it as a bug and fix it -- either way,
  this must be a deliberate, documented decision, not an accidental
  translation artifact either direction.
* **Replay buffer sampling is WITH replacement**, unlike the already-ported
  `TrainData.create_batch` (without replacement) -- do not reuse that
  method for `ReplayBuffer.sample_mini_batch`.
* **Training-step ordering**: within one environment step inside
  `Trainer.train()`, the order is plan -> step -> fit-from-buffer (using
  the buffer as it stood BEFORE this step's experience is added) ->
  maybe-evict-old -> add-new-experience -> advance state. The just-taken
  experience is never available to the same step's fitting.
  `fitMemoryFromReplayBuffer` samples and fits `nFits` INDEPENDENT
  mini-batches per single environment step (not once).
  `LongMemoryRbf.fit(data)` (the 1-arg overload actually used everywhere)
  always runs exactly 1 epoch internally
  (`memorySettings.nEpochs()` for the shipped presets is also `1`, so the
  2-arg overload's ignored `nFits` parameter never differs from what
  would happen anyway in this chapter -- but preserve the "1-arg fit
  always uses `nEpochs()`, 2-arg's own `nFits` argument is dead" structure
  faithfully if the `LongMemory` interface is kept parallel to Java's).
* **Two distinct planners, two distinct depths**: the planner embedded in
  `TrainerDependencies` (used during `Trainer.train()`, `maxDepth=10`,
  10ms retry budget) is NOT the same planner used by
  `ExecutorPong`/`RunnerShallowPlannerFittedMemory`'s before/after
  demonstration runs (`maxDepth=3`, 100ms retry budget, freshly
  constructed for each of the two demo runs). The demonstration
  deliberately uses a much shallower planner than training to showcase
  the fitted memory's bootstrapping benefit -- do not collapse these into
  one shared `Planner` instance.
* **Random-number handling**: every randomness source in this chapter
  (`FactoryStatePong.random()`, `ActionSelectorPong`'s shuffle/switch
  logic, `ReplayBuffer`'s sampling/eviction indices) is unseeded
  (`Math.random()`-backed), matching this project's established
  "no seeding" convention -- no seeded `random.Random` instance needed.
* **Episode/rollout reset logic**: `Trainer.train()` samples a FRESH
  random start state every episode (`stateSupplier.get()`, i.e.
  `FactoryStatePong.random()`) -- there is no fixed or curriculum start
  state, and no state persists across episodes. Within `Planner.plan`,
  each individual rollout also re-queries `stateProvider.get()` (a
  no-op for the constant-lambda callers actually used in production, but
  technically re-invoked every rollout, not cached once per `plan()`
  call) -- faithful to preserve even though it has no observable effect
  given how `stateSupplier` is always wired as a constant closure over
  the current step's `state` in every shipped call site.
* **Terminal condition**: episodes/rollouts end ONLY on a missed paddle
  (`isFail == isTerminal` always in `EnvironmentPong`, no separate "won"
  terminal state, no time-based termination inside the environment
  itself) -- any episode/step-count cap is enforced entirely by the
  OUTER `Counter`s in `Trainer`/`ExecutorPong`/`Planner`'s
  `settings.maxDepth()` rollout-length cap, never by the environment.

## 7. Existing Java tests

`src/test/java/chapters/ch14/` (14 files; 2 `@Disabled` tests found, both
explicitly marked "time consuming" -- `TestLongMemoryRbf
.testFitUsingBuffer_AllStatesToFunction` and `TestTrainer
.givenTrainer_whenTrain_thenCorrectMemValueForDoomedState` -- per
`CLAUDE.md`, do not delete these; translate them and keep them
appropriately marked/skipped in Python with the same "time consuming"
justification, e.g. `@pytest.mark.skip(reason="time consuming")`, exactly
mirroring how chapter 12's `TestTrainer` disabled tests were already
handled):

* `TestEnvironmentPong1`/`TestEnvironmentPong2` -- extensive physics/reward
  coverage: paddle-hit reward positive, missed-paddle reward negative +
  terminal + fail; paddle movement/clipping at both edges; heading
  reflection on horizontal/vertical/corner hits with exact expected
  angles; ball speed magnitude preserved through reflection; `timeStill`
  reset-on-move vs accumulate-on-idle vs reset-on-hit (with/without
  simultaneous move); reward differences isolate the `timeStill` bonus,
  the move penalty (`-1` applied identically to both `left`/`right`), and
  the fail penalty (`<= -100`, i.e. `penFail` alone or combined with
  other terms); **step does not mutate the input state** (immutability
  check -- important if the Python `StatePong` uses mutable fields
  anywhere, prefer an immutable/frozen dataclass or always construct a
  new instance in `step`, never mutate in place).
* `TestFiniteState` -- straightforward geometry checks for each of the 4
  key booleans (parallel-to-paddle, hit-vert, hit-hor, hit-paddle) against
  hand-placed ball/paddle positions.
* `TestActionSelectorPong` -- sequence length equals `depth`; with
  `probChange=0.5` the generated sequence has 1 or 2 distinct actions and
  NEVER contains both `left` and `right`; with `probChange=0` exactly 1
  distinct action appears (no switching). **None of these tests assert
  which specific action is picked first**, consistent with the
  always-index-0 quirk noted in `## 2`/`## 6` being safe to reproduce
  without breaking any existing test.
* `TestActionSequenceRollerPong` -- a few `still` actions from a
  moderate-height ball: not terminal, zero accumulated reward (tolerance
  0.001) since no hit/fail/move occurred yet; MANY `still` actions (100):
  eventually terminal+fail (ball inevitably reaches bottom), non-zero
  accumulated reward, and `nSteps() < nActions` (rollout stopped early on
  termination, per the off-by-one caveat in `## 2`/`## 6` this comparison
  still holds since `nSteps` in the failing case does NOT get the
  bootstrap-value increment).
* `TestLongMemoryRbf` -- kernel count = `nk * nk`; freshly-constructed
  memory reads `0.0` everywhere (matches the zero-weight-init assumption
  `RunnerShallowPlannerFittedMemory` relies on, `## 3`); fitting one
  `(timeHit, deltaX)` point 1000 times converges the read there to the
  target value (tolerance 0.001); fitting many random points sampled from
  a simple step function target (`timeHit < deltaX ? -10 : 0`) 10,000
  times produces reasonably accurate reads elsewhere (tolerance 3, and
  deliberately excludes points where `|deltaX - timeHit| <= 0.1`, i.e.
  near the target function's discontinuity, from the accuracy check) --
  a genuinely useful numeric regression test for the RBF fitting
  integration, worth porting faithfully including the discontinuity
  exclusion band.
* `TestMiniBatchAdapterPong` -- a fresh dependency's long memory reads
  `~0` for any random reduced state; adapting a single experience from
  `midMidNorth()` (heading north from mid-mid, `still` action) produces a
  mini-batch whose single input row is `[1.5, 0]` (approximately, within
  tolerance 0.1: `timeHit≈1.5`, `deltaX≈0`) with target output `0`
  (**a concrete numeric ground-truth worth reproducing exactly**, not
  just a shape/smoke check); the `doomed()` state's reduced state has
  `deltaX > xMid` and `timeHit < deltaX` (a directional sanity check, not
  exact values).
* `TestPlannerWithAlwaysZeroMemory` -- extensive scenario coverage using
  `LongMemoryZero` (always-zero bootstrap): ball-mid/paddle-mid ->
  planner succeeds, best actions include `still`; ball-mid/paddle-right
  -> succeeds, best actions include `left`; ball-right/paddle-right ->
  succeeds, best actions include `still`; ball-right/paddle-mid ->
  succeeds, best actions include `right`; several genuinely "doomed"
  geometric configurations (ball on the opposite side from the paddle,
  heading straight down, no time to react) -> `isAllRolloutsFailed()` AND
  `isSecondRolloutTry()` both true (i.e. even the time-based fallback
  retry cannot find a saving action) -- these are the tests that most
  directly exercise the two-phase retry logic from `## 2`/`## 6` and are
  worth reproducing with the exact same geometric inputs to validate a
  faithful physics/planner port. `returnBest() > -100` in every
  succeeding case (never as bad as a guaranteed fail).
* `TestPlannerZeroShallowPlanner` -- compares a normal-depth planner
  (finds `left` as part of the best action sequence when the ball is far
  left and the paddle is far right) against a `maxDepth=5` shallow
  variant of the SAME scenario, which does NOT find `left` in its best
  sequence (too shallow to look far enough ahead to justify moving left)
  -- a direct, testable demonstration of exactly the "shallow planner
  needs help" premise the whole chapter is built around, valuable to
  port faithfully as a behavioral regression test.
* `TestRecorder` -- straightforward `add`/`trajectory` accumulation
  checks for `MeasuresCombLP`/`Recorder`.
* `TestReplayBuffer` -- size tracking; mini-batch size equals
  `min(bufferSize, sizeMiniBatch)`; **sampling with replacement is
  implicitly exercised but not directly asserted** (the test only checks
  the sampled batch CONTAINS specific buffer elements, all of which are
  the same `EXP` constant in this test, so replacement-vs-not is not
  actually distinguishable from this test alone -- still implement
  with-replacement sampling per the source code, not per what this
  particular test would tolerate).
* `TestStatePong` -- construction/getter roundtrips; `isOkPosBallAndPaddle`
  true/false cases; `newPosBall`/`newXPosPaddle` pure-function correctness;
  `copy()` produces an equal-but-independent copy (mutating the copy's
  derived values doesn't affect the original -- consistent with
  `newPosBall`/`newXPosPaddle` being non-mutating pure functions in the
  first place, so this test is really checking that `copy()` itself
  doesn't accidentally alias any field); `equals`/`hashCode` consistency.
* `TestTimeToHitFloorCalculator` -- heading-direction sanity checks:
  north takes longer than south to hit bottom (has to fall further,
  first up then down... actually reflects off the top wall first);
  south-east lands with `xBall > xMid` (moved right); south-east takes
  longer than straight south (diagonal path is longer); starting higher
  up (`yMaxMinusHalfRadiusBall` instead of `yMid`) takes longer than
  starting at `yMid`.
* `TestTrainer` -- only the disabled long-running convergence test (`##`
  above); no other `TestTrainer` cases are shipped enabled.

## 8. Plotting behavior

Two distinct plot types, both matplotlib-native concepts already used
elsewhere in this Python project:

* **Training/execution progress (stair-step line charts)**
  (`RecorderPlotter` -> Python equivalent): one chart per measure
  (`N_STEPS`, `SUM_REWARDS`), x-axis = **trial/episode index** (`0, 1, 2,
  ...`, i.e. a plain running count of completed episodes/trials, NOT
  wall-clock time or environment step count), y-axis = the measure's
  per-episode total (total steps survived, or total reward accumulated)
  for that one episode, rendered as a **stair/step plot** (matplotlib
  `ax.step(x, y, where="post")`), single series, no legend, x-axis
  labeled "Trial", y-axis labeled "N. steps" or "Return" respectively, no
  title text in the Java version (blank title). This is produced THREE
  times conceptually across the chapter's two runner calls (once for the
  pre-training `execution_empty_memory` run's `N_TRIALS=10` evaluation
  trials, once for the post-training `execution_fitted_memory` run's 10
  trials) -- `Trainer.train()`'s OWN internal `Recorder` (500 training
  episodes) is built but **never actually plotted by the shipped
  runner** (`trainer.getRecorder()` exists via `@Getter` but
  `RunnerShallowPlannerFittedMemory` never calls
  `RecorderPlotter.of(trainer.getRecorder(), ...)` -- only the two
  `ExecutorPong` recorders get plotted). Worth flagging: a Python port
  could optionally ALSO plot the training-time recorder for extra
  insight into training progress, but this would be new behavior beyond
  what the Java reference actually does -- not required, and if added
  should be clearly distinguished as an addition, not a faithful port.
* **Fitted long-memory heat map** (`showMemory` in the runner, backed by
  `FactoryPlotData.getGridData` + `HeatMapChartCreator`): a single 2D
  heat map over a `HEAT_MAP_RESOLUTION=100` x `100` grid, x-axis =
  "deltaX" (paddle-ball horizontal distance at predicted ball-hits-floor
  time, range `[0, xMax]`), y-axis = "timeHit (s)" (predicted time until
  the ball reaches the floor, range `[0, timeMaxHitBottom]`), color =
  the fitted memory's value estimate at that `(timeHit, deltaX)` reduced
  state, title "Memory values", axis ticks shown, no per-cell numeric
  labels (`showDataValues(false)`). This is exactly the same
  "grid-data -> `ax.pcolormesh(...)`" pattern already used by
  `src/chapters/ch11/plotting/heat_maps_agent_plotter.py` and
  `src/chapters/ch8/plotting/agent_parking_memory_heat_map_plotter.py`
  -- reuse that style directly rather than inventing a new heat-map
  helper from scratch. Educational meaning: the trained value function
  should show LOW (bad) values where `timeHit` is small relative to
  `deltaX` (ball about to hit the floor far from the paddle -- almost
  certainly a miss) and HIGHER values where the paddle has time to reach
  the ball's landing spot -- directly testable against the
  `TestLongMemoryRbf`/`TestMiniBatchAdapterPong` mocked-target shape
  (`timeHit < deltaX -> -10, else -> 0`) used in the Java tests.

## 9. Suggested Python files

Following `CLAUDE.md`'s package-mapping convention
(`chapters/ch14` Java -> `src/chapters/ch14` Python,
`run/java/ch14` -> `run/ch14`, `test/java/chapters/ch14` ->
`tests/chapters/ch14`) and the existing repo layout style seen in
chapters 9/11 (flat-ish modules per concern, snake_case, dataclasses over
Lombok records/builders):

```
src/chapters/ch14/
  domain/
    environment/
      environment_i.py          (Protocol/ABC, or just a type alias -- optional)
      experience.py              (Experience dataclass, .of(...))
      step_return.py             (StepReturn dataclass)
    planner/
      action_selector_i.py       (Protocol)
      action_sequence_roller.py  (ActionSequenceRoller)
      best_rollout.py            (BestRollout)
      planning_status.py         (PlanningStatus)
      rolling_result.py          (RollingResult)
      planner.py                 (Planner, two-phase plan())
    trainer/
      trainer.py                 (Trainer.train())
      trainer_dependencies.py    (TrainerDependencies dataclass + helper methods)
      replay_buffer.py           (ReplayBuffer, with-replacement sampling)
      mini_batch_adapter_i.py    (Protocol)
    interfaces/
      long_memory.py             (LongMemory Protocol)
      executor_i.py              (Protocol)
      recorder_i.py              (Protocol)
      state_interpreter_i.py     (Protocol)
    settings/
      trainer_settings.py
      planning_settings.py
      memory_settings.py
  implem/
    pong/
      action_pong.py             (ActionPong enum)
      pos_xy.py, velocity_xy.py
      finite_state.py
      state_pong.py
      pong_settings.py
      environment_pong.py
      action_selector_pong.py    (preserve the always-index-0 quirk, see ## 6/10)
      executor_pong.py
    pong_memory/
      state_long_pong.py
      long_memory_rbf.py         (wraps src/core/nextlevelrl/radial_basis/rbf_network.py)
      long_memory_zero.py
      state_interpreter_pong.py
      state_adapter_pong.py
      mini_batch_adapter_pong.py
      ball_hit_floor_calculator.py
      ball_hit_floor_result.py
  factory/
    factory_pong_settings.py
    factory_planning_settings.py
    factory_trainer_settings.py
    factory_memory_settings.py
    factory_planner.py
    factory_state_pong.py
    factory_dependencies.py
    factory_plot_data.py
  plotting/
    measures_comb_lp.py          (dataclass with reward accumulation, see ## 4 Accumulator note)
    measures_comb_lp_enum.py     (Enum with description + extractor callable)
    recorder.py
    recorder_plotter.py          (matplotlib ax.step(..., where="post"))

src/core/gadget/timer/cpu_timer.py   (new -- see ## 4)
src/core/gadget/math/accumulator.py  (new, optional -- see ## 4, or fold into MeasuresCombLP)

run/ch14/
  runner_shallow_planner_fitted_memory.py   (no server/animation params)
  # RunnerPongViewer / pong_animation: intentionally NOT ported (## 2)

tests/chapters/ch14/
  test_environment_pong.py       (merge TestEnvironmentPong1 + 2)
  test_finite_state.py
  test_action_selector_pong.py
  test_action_sequence_roller_pong.py
  test_long_memory_rbf.py        (keep the slow buffer-fit test skipped)
  test_mini_batch_adapter_pong.py
  test_planner_with_always_zero_memory.py
  test_planner_zero_shallow_planner.py
  test_recorder.py
  test_replay_buffer.py
  test_state_pong.py
  test_time_to_hit_floor_calculator.py
  test_trainer.py                (keep the slow convergence test skipped)
```

## 10. Risks and ambiguities

* **`ActionSelectorPong`'s always-index-0 first action** (`## 2`/`## 6`):
  the Java `RandUtil.getRandomIntNumber(0, N_ACTIONS-1)` call with
  `N_ACTIONS=2` always returns `0` due to how Java's
  `(int)((Math.random()*(maxExclusive-min))+min)` truncates -- the
  apparent "randomly pick the starting action of the rollout" is
  DETERMINISTIC in the shipped Java. No test distinguishes this from
  genuine randomness. This is the single biggest judgment call in this
  chapter's translation: reproduce the deterministic quirk exactly (safe,
  literal, but perpetuates what looks like an unintended bug), or treat
  it as a bug and genuinely randomize (changes rollout action-sequence
  statistics, and hence very likely changes exact planner outputs/best
  actions in ways no longer directly comparable to the Java reference).
  Recommend: preserve the quirk (deterministic `selected_items[0]`) for
  faithful behavioral parity, but leave a clear code comment explaining
  why, so a future maintainer doesn't "clean it up" unknowingly.
* **`ActionSequenceRoller`'s `nSteps` off-by-one** (`## 2`/`## 6`): the
  bootstrap-value append happens before `nSteps` is computed, so
  `nSteps` is inflated by 1 whenever a rollout ends non-terminal. No
  production code path reads `nSteps` for anything besides
  `TestActionSequenceRollerPong`'s `nSteps() < nActions` assertion
  (which holds regardless, since that test's rollout DOES terminate). Low
  risk either way, but should be a deliberate choice, documented in code,
  not an accident.
* **`RunnerShallowPlannerFittedMemory` relies on RBF weight
  zero-initialization instead of `LongMemoryZero`** to represent the
  "before training" state (`## 3`) -- the Python `RbfNetwork.of(...)`
  already initializes weights to `0.0` (confirmed in
  `src/core/gadget/training/weights.py`'s `all_with_value` default
  supplier usage in `RbfNetwork.of`), so this should carry over
  correctly without special handling, but is worth a small
  sanity-checking test (mirroring `TestLongMemoryRbf.testReadAny`) to
  confirm the Python `RbfNetwork.of(...)` really does read `0.0`
  everywhere immediately after construction.
* **`Planner`'s second-try wall-clock timing is inherently
  non-deterministic and hardware-speed-dependent** -- `maxTimeInMs=10`
  (training) or `100` (test/executor) real milliseconds determines how
  many rollouts the fallback try gets through before giving up. Any
  Python test asserting exact rollout COUNTS from the second try would be
  flaky; the shipped Java tests correctly only assert boolean outcomes
  (`isAllRolloutsFailed`, `isSecondRolloutTry`), not counts -- follow the
  same discipline in ported tests, and be aware that a `CpuTimer` based
  on `time.perf_counter()` will behave equivalently but is not literally
  comparable in elapsed-rollout-count to the JVM's timing.
  `python-fixer`/CI environments may need generous enough
  `maxTimeInMs`/`minNofIterations` (or a monkeypatched timer) to avoid
  system-load-dependent flakiness in slow-CI scenarios, particularly for
  `TestPlannerWithAlwaysZeroMemory`'s "doomed state" tests that rely on
  the second try genuinely exhausting its time budget.
  `RunnerShallowPlannerFittedMemory`'s FULL `.forRunning()` training
  (`maxEpisodes=500`) plus repeated RBF fitting is likely too slow for a
  smoke test -- use a drastically reduced episode/step count (mirroring
  `FactoryTrainerSettings.forTestLongMemFit()`'s smaller `maxEpisodes=300,
  maxStepsPerEpisode=3` preset, or smaller still) for any Python runner
  smoke test, per `CLAUDE.md`'s "small workloads" guidance.
* **`FactoryDependencies.forTest`'s "planning/memory settings always at
  test-level regardless of passed-in trainerSettings"** (`## 2`) is a
  slightly surprising asymmetry (only `trainerSettings` is
  parameterized, `planningSettings`/`memorySettings` are hard-coded to
  `.forTest()` inside `.forTest(trainerSettings)`) -- preserve this
  asymmetric signature rather than "fixing" it to take all three settings
  as parameters, since several Java tests rely on exactly this fixed
  combination (e.g. `TestMiniBatchAdapterPong`, `TestReplayBuffer`,
  `TestTrainer` all call `FactoryDependencies.forTest(someTrainerSettings)`
  expecting test-level planning/memory settings alongside whatever
  trainer settings preset they passed).
* **Vestigial/unused fields** worth a final decision either way (keep for
  structural parity vs. drop as dead weight): `JumperParameters`-style
  `PongSettings.speedPaddleMax` (never read), `MemorySettings.batchSize`
  (never read), `LongMemory.fit(data, nFits)`'s `nFits` parameter (ignored
  by `LongMemoryRbf`, always raises in `LongMemoryZero`). None affect
  observable behavior either way; recommend dropping them in the Python
  port per `CLAUDE.md`'s anti-boilerplate guidance UNLESS the team wants
  maximum 1:1 structural comparability with the Java source for
  readers following along in the book.
* **`core.foundation.gadget.math.Accumulator` core-vs-chapter-local
  placement** (`## 4`) is a genuine judgment call for `core-converter` --
  flagged there, not re-flagged here besides this pointer.
