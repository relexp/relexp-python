# Chapter 13 Analysis (Java -> Python)

Analysis only. No Python or Java files were created or modified.

## 1. Chapter purpose

Chapter 13 introduces **Monte Carlo Tree Search (MCTS)**. The code is a
generic, scenario-agnostic MCTS engine (select -> expand -> simulate ->
backpropagate, built around a mutable tree of `Node`s with UCT-based
selection) plus two concrete scenarios that plug into it via a small
`EnvironmentI<S, A>` interface:

* **jumper** (`chapters.ch13.implem.jumper`) — a tiny discrete "climb
  while moving forward" problem, used mainly so the resulting search tree
  is small enough to print/plot as a readable Graphviz graph. Falling
  (choosing "no move" while at height > 0) ends the episode with a
  penalty; certain `(height, x)` cells award a coin reward.
* **lane_change** (`chapters.ch13.implem.lane_change`) — a continuous-state
  car lane-change problem (bicycle/single-track kinematic model, discrete
  steering-angle actions), used to show MCTS on a more realistic control
  task, including a live animation of the search (out of scope, see `## 9`).

RL/search concepts demonstrated: UCT selection
(`value + c*sqrt(ln(parentCount)/childCount)`, unvisited child = `+inf`),
tree expansion by randomly picking one untried action, rollout/simulation
via a pluggable policy function to a terminal state or depth cap, and
**backpropagation with two different (discount, learning-rate) regimes**
depending on whether the simulated rollout ever failed ("defensive
backup" vs. normal backup) — a non-standard MCTS twist specific to this
book's implementation, not textbook MCTS.

`docs/chapter-13.md` is accurate against the source for everything checked
in this analysis (package layout, runners, code flow, "no animation
package needed" caveat). No documentation/behavior inconsistency found.

## 2. Relevant Java files

### CHAPTER -- domain: generic MCTS engine (`chapters.ch13.domain`)

* `environment.EnvironmentI<S,A>` -- one method, `step(state, action) ->
  StepReturnI<S>`. The entire contract a scenario must satisfy.
* `environment.StepReturnI<S>` -- record `(stateNew, isTerminal, isFail,
  reward)`.
* `environment.Experience<S,A>` -- record `(state, action, reward,
  stateNew, isTerminal, isFail)`; `Experience.of(state, action,
  stepReturn)` builds it from a `StepReturnI`; `Experience.noTerm(state,
  action, reward, stateNew)` builds a synthetic non-terminal one (used
  only for the tree's synthetic root, where `state=action=null,
  reward=0`).
* `searcher.core.Searcher<S,A>` -- **the main MCTS loop**
  (`search(root[, animation])`): for `maxIterations` iterations:
  1. reset `Variables` (current=root, empty path), push root onto path;
  2. **traverse**: while current node is non-terminal AND all its actions
     are already tried AND path length < `maxTreeDepth`: move to
     `Selector.selectFromTriedActions(current)` (UCT), push onto path;
  3. **expand**: if the node reached by traversal is expandable
     (non-terminal) AND path is still below `maxTreeDepth`:
     `Expander.expand(current)` -> one new child node, push onto path;
  4. **simulate**: if that node is non-terminal (`isSimulate()` == same
     condition as `isExpandable()`, i.e. `!isTerminal()`):
     `Simulator.simulate(current, path)` mutates `path`'s `simulation`
     list in place;
  5. **backpropagate**: `BackPropagator.update(path)` on every iteration
     unconditionally (even if steps 3/4 were skipped, e.g. because the
     traversal already landed on a terminal node);
  6. after backprop, recompute `TreeInfo`, re-extract the optimal path via
     `OptimalPathExtractor`, and (if an animation is attached) call
     `animation.postStep`/`postEpisode` -- these calls are pure
     side-effects for the (out-of-scope) live animation and have **no
     effect on the search itself** in the non-animated runners.
  7. returns the whole `Tree` (same root object, mutated in place) after
     all iterations.
  `search(root)` (no animation) delegates to `search(root,
  AnimationLaneChange.empty())` -- **in Python this collapses to just
  `search(root)`, no animation parameter needed at all** (same simplification
  as chapter 12's `TrainerPendulum.train()`, per `## 9`).
* `searcher.core.OuterDependencies<S,A>` -- what a scenario must supply:
  `SearcherParameters`, `EnvironmentI<S,A>`, a node-naming function
  `Function<Experience<S,A>,String>` (must produce **unique** names --
  used as Graphviz node IDs), and a rollout policy
  `Function<S,A>`.
* `searcher.core.Dependencies` / `SearchWorkers` -- internal wiring:
  `SearchWorkers.of(outer)` builds the four worker objects
  (`Selector`, `Simulator`, `BackPropagator`, `Expander`) plus a
  `CpuTimer` from the `OuterDependencies`; `Dependencies` just bundles
  `OuterDependencies` + `SearchWorkers` and exposes convenience
  accessors (`maxIterations()`, `maxTreeDepth()`, `getSelector()`, etc.)
  used by `Searcher`. **These two classes are pure plumbing** -- in
  idiomatic Python, `Searcher` can just hold the four workers + params
  directly (or a single small dataclass), no need for two nested wrapper
  records (per `CLAUDE.md`'s "avoid unnecessary wrapper classes").
* `searcher.core.SearcherParameters` -- record: `uctExploration,
  maxTreeDepth, maxDepth, maxIterations, discountNormal,
  discountDefensive, learningRateNormal, learningRateDefensive`. Note
  **two different depth caps**: `maxTreeDepth` bounds how deep the
  *tree-traversal/expansion* phase can go (checked in `Searcher.traverse`
  and `.expand` via `Variables.isTreeBelowMaxDepth`, which compares
  `path.info().lengthNodesTree()` -- i.e. only the nodes-in-tree count,
  not simulation length); `maxDepth` bounds the *simulation/rollout*
  phase (checked in `Simulator.isContinueSimulation` against
  `depth = path.info().lengthNodesTree()` incremented once per rollout
  step, i.e. rollout depth is counted starting from the tree depth at
  the point simulation began, not from 0).
* `searcher.core.Variables<S,A>` -- **package-private mutable per-iteration
  state**: `current` node, `path`. `isNotExpandable()` = `!isTerminal &&
  isAllActionsTried`. This is Java's imperative-mutation idiom for the
  loop body; in Python this can be a small local dataclass or just plain
  local variables inside `Searcher.search`'s loop body -- no need to keep
  it as a separate class.

* `searcher.workers.Selector<S,A>` -- **UCT selection**.
  `selectFromTriedActions(node)` uses `searchSettings.uctExploration()`;
  `selectGreedyFromTriedActions(node)` forces exploration constant to `0`
  (used only by `OptimalPathExtractor`, i.e. "best known path" = greedy
  UCT with no exploration term). Per child:
  `value = childCount==0 ? +inf : childValue + uctExploration *
  sqrt(log(parentCount)/childCount)`. Picks the **max**-value child among
  `node.info().triedActions()` (raises if empty -- selection is only ever
  called on a node with at least one tried action). Ties are broken by
  whatever order `HashMap`/stream `.max()` returns in Java -- **not
  guaranteed deterministic**; the Python port does not need to replicate
  Java's exact hash-iteration tie-break, any deterministic-or-not
  `max` over the child map is behaviorally equivalent (confirmed by
  `TestSelector.childsSameValues`, which asserts either child is
  acceptable when tied).
* `searcher.workers.Expander<S,A>` -- `expand(node)`: pick a uniformly
  random **non-tried** action (`RandUtil.getRandomIntNumber(0,
  actions.size())`, raises if none available), step the environment from
  `node.info().state()`, build a new child `Node` (name from
  `nameFunction`, parent link, the new `Experience`, and the SAME
  `actionsAvailable` list the parent had -- i.e. all scenarios have a
  fixed, state-independent action set), attach it as a child, return it.
* `searcher.workers.Simulator<S,A>` -- `simulate(nodeStart, path)`
  **mutates `path` in place** (appends `Experience`s to
  `path.simulation`), starting from `nodeStart`, using the pluggable
  `rolloutPolicy` (NOT random-uniform by default -- e.g. lane_change's
  default rollout policy is 80%-favor-zero-steering, see `## 2`
  factory section) at every rollout step, continuing while
  `!node.info().isTerminal() && depth < maxDepth` (depth starts at the
  path's tree length and increments once per simulated step -- see note
  above on `maxDepth` semantics). Synthetic simulation nodes are named
  `"d" + depth` (not unique across iterations/simulations, but simulation
  nodes are never added to the tree itself -- they exist only inside
  `path.simulation`, a transient list consumed by `BackPropagator` and
  discarded after the iteration, so name collisions there are harmless
  and never reach the Graphviz output).
* `searcher.workers.BackPropagator<S,A>` -- `update(path)`: determines
  `isDefensiveBackup = path.info().isAnyFail()` (true if **any** node in
  the tree portion of the path OR any experience in the simulation portion
  has `isFail=true`), picks `(discount, learningRate)` = defensive or
  normal pair accordingly, computes `returns =
  path.info().returns(discount)` (see `PathInfo` below for the **exact**
  formula -- it is not the "textbook" per-position discounted return, see
  `## 6`), then for each **tree node** in the path (only tree nodes, not
  simulation experiences) calls `node.update(learningRate,
  returns.get(nodes.indexOf(node)))`. Returns whether this backup was
  defensive (only used for a print, not further behavior in the shipped
  runners).
  **Caution**: `returns.get(nodes.indexOf(node))` re-does an `O(n)`
  `indexOf` lookup per node inside the loop rather than using the loop
  index directly -- purely a Java performance quirk (harmless since paths
  are short), not a behavioral detail; a Python port should just use
  `enumerate(nodes)` and index `returns` directly, this is a safe,
  meaning-preserving simplification.

* `searcher.path.Path<S,A>` -- two parallel lists: `nodes` (tree-traversal
  phase, i.e. actual `Node` objects added to the tree this iteration) and
  `simulation` (rollout phase, `Experience`s, never materialized as tree
  `Node`s). `Path.init()` = both empty; `reset()` clears both (reused
  every iteration by `Searcher`, one `Variables`/`Path` instance across
  the whole `maxIterations` loop, mutated in place each iteration).
* `searcher.path.PathInfo<S,A>` -- computed view over a `Path`:
  * `rewardsTree()` -- `[n.info().reward() for n in nodes]` (each tree
    node's own single-step reward, from its own `Experience`).
  * `rewardsSimulation()` -- rewards from the simulation experiences.
  * `rewardsTreeAndSimulation()` -- **tree rewards first, then simulation
    rewards, concatenated** (`ListUtil.merge`, i.e. simple list
    concatenation preserving order).
  * `returns(discount)` -- **the formula that matters most**:
    `rewardsDiscounted[i] = rewardsTreeAndSimulation[i] * discount**i`
    (0-indexed from the START of the whole tree+simulation reward list,
    i.e. absolute position in the combined list, NOT relative to any
    query position), then `returns[i] = sum(rewardsDiscounted[i:])`
    (reverse cumulative sum, i.e. suffix sum). See `## 6` for why this
    means node *i*'s backed-up return already carries an extra
    `discount**i` factor baked in relative to what a "return computed
    from that node's own position" would naively suggest -- **preserve
    this exactly**, it is what `BackPropagator` actually uses to update
    every tree node's value.
  * `returnForPosInPath(pos, discount)` -- a **different, correctly
    position-relative** computation: takes the reward sublist starting at
    `pos`, re-applies `discountedElements` (now indexed from **0 at
    `pos`**, not from the start of the whole list), sums it. This is
    `sum_{j=pos}^{end} reward[j] * discount**(j-pos)` -- the "textbook"
    discounted return from position `pos`. Only used by
    `TestPath.correctPath` in the shipped code (not by any production
    runner) -- still worth porting faithfully as it is a real, tested
    piece of behavior with a genuinely different formula from
    `returns()`.
  * `isAnyFail()` -- true if any tree node OR any simulation experience
    has `isFail`.
  * `valuesTree()` -- current `.value()` of each tree node (used only by
    tests, to check before/after backprop).
* `searcher.path.OptimalPathExtractor<S,A>` -- `extract(root)`: starting
  at root, repeatedly `selectGreedyFromTriedActions` (UCT with
  exploration=0, i.e. pure exploitation / highest mean value) while the
  current node is non-terminal and NOT a leaf (`isLeaf()` = "not all
  actions tried" -- so extraction stops the moment it reaches a node that
  still has an untried action, even if it has some tried children).
  Returns a `Path` whose `nodes` list is the greedy best-known path (no
  simulation component). Used both by `Searcher` internally every
  iteration (for the optional animation) and by every runner/test after
  the full search to report/plot the "best path found".

* `tree.Node<S,A>` -- `name, experience, statistics, family, info` (the
  `info` is a lazily-attached back-reference wrapper, see `NodeInfo`
  below). `Node.of(name, parent, experience, actionsAvailable)` --
  `actionsAvailable` is the FULL fixed action list for the scenario
  (same list passed to every node, not computed from state -- there is no
  state-dependent action-masking anywhere in this chapter).
  `update(learningRate, sumReturns)` delegates to `Statistics.update`.
  `equals`/`hashCode` are based on `(name, experience)` -- note **name
  must be unique** for equality/HashMap correctness (this is exactly why
  the node-naming functions generate random 3-5-digit strings: collision
  risk is nonzero but treated as negligible for the runners' iteration
  counts).
* `tree.NodeInfo<S,A>` -- read-only-ish view over a `Node` exposing:
  `action()`/`reward()`/`state()` (all read from `node.experience`,
  `state()` specifically reads `experience.stateNew()` -- i.e. a node's
  "state" IS the post-transition state, see `## 6`), `parent()`,
  `children()`, `childForAction(action)` (linear search, `null` if
  absent), `value()`/`count()` (delegate to `Statistics`),
  `isAllActionsTried()` = `nChildrens() == actionsAvailable.size()`,
  `isLeaf()` = `!isAllActionsTried()`, `triedActions()` /
  `nonTriedActions()` (set-difference against the fixed action list),
  `isTerminal()`/`isFail()` (from `experience`), `isExpandable()` =
  `isSimulate()` = `!isTerminal()` (same condition, two names for
  readability in `Searcher`).
* `tree.Family<S,A>` -- just `(parent, children: MutableList)`, `isRoot()`
  = `parent == null`. Trivial -- in Python this can likely be folded
  directly into `Node` (parent + children fields) rather than kept as a
  separate wrapper class, per `CLAUDE.md`'s anti-boilerplate guidance;
  the Java 3-way split (`Node`/`NodeInfo`/`Family`) is a Java idiom for
  encapsulation that adds no behavior worth preserving 1:1.
* `tree.Statistics` -- `count` (int), `value` (double, running mean).
  `update(learningRate, singleReturn)`: `count++; value += learningRate/
  count * (singleReturn - value)` -- an **incremental weighted mean**
  (Welford-style running average scaled by `learningRate`; with
  `learningRate=1.0` this is the exact arithmetic mean of all returns
  ever backed up to this node; with `learningRate<1.0` -- used only for
  the "defensive" backup regime -- later returns are down-weighted
  relative to a plain running mean). `initial()` = `(count=0, value=0)`.
  Two unused constants (`LEARNING_RATE=1.0`, `K=100000.0`) are dead code
  (a no-arg `update(singleReturn)` overload exists using `LEARNING_RATE`
  but is never called anywhere in the shipped chapter -- only the
  2-arg `update(learningRate, singleReturn)` is ever used, always with an
  explicit learning rate from `SearcherParameters`). `K` is entirely
  unused. Safe to drop both in the Python port.
* `tree.Tree<S,A>` -- `(root, info)`, `Tree.of(root)` lazily builds
  `TreeInfo`. `toString()` recursively pretty-prints the whole tree
  (depth-indented) -- useful for the jumper runner's console dump, not
  load-bearing behavior.
* `tree.TreeInfo<S,A>` -- read-only aggregate queries over a `Tree`:
  `depth()` (max depth, leaves defined as `nChildrens()==0`),
  `numberOfNodes()` (recursive count, **note**: the recursion's base case
  returns `count` unchanged for leaves and otherwise
  `recursiveCountNodes(child, count) + 1` per child -- this undercounts
  the root itself relative to a naive "1 + sum of children's own counts"
  scheme, but is exactly what `TestTree` asserts against
  (`tinyTree()` -- 1 root + 2 children -- asserts
  `numberOfNodes()==3`, so the existing recursion IS correct for that
  shape; **do not "clean up" this recursion without re-verifying against
  `TestTree` and `TestSearcherJumper`'s `sizeTree > 5` assertion** -- the
  safest port is a straightforward direct translation, or an
  independently-written-and-tested equivalent, not a "simplified"
  rewrite assumed-correct by inspection).
  `nodesAtDepth(depth)` (all nodes at exactly that depth, root=depth 0),
  `numberOfNodesMaxAnyDepth()` (max width across all depths, used by the
  animation's heat map grid sizing -- irrelevant to non-animation
  Python), `minValue()`/`maxValue()` (extreme node value anywhere in the
  tree, also animation-only in the shipped code).

### CHAPTER -- implem/jumper (`chapters.ch13.implem.jumper`)

* `ActionJumper` -- enum `up(delta=+1), n(delta=0)`. `actions()` = fixed
  2-element list in this declaration order (order matters only for
  reproducibility of `nonTriedActions()`/iteration, not for correctness).
* `StateJumper` -- `(height: int, xPos: int)`. `zeroHeight()` = `(0,0)`;
  `ofHeight(h)` = `(h,0)`; `of(height,xPos)`. `createNext(action)` =
  `(height+action.delta, xPos+1)`; `createNextSameHeight()` =
  `(height, xPos+1)` (used only when already at ground level past `x=0`,
  see below). `equals`/`hashCode` -- **`hashCode` uses ONLY `height`**,
  not `xPos` (a real Java hash/equals asymmetry: two states with the same
  height but different x are `!equals()` but hash identically) --
  irrelevant in Python since dataclass `__eq__`/`__hash__` would normally
  be generated consistently; **do not replicate this Java quirk**, use a
  normal frozen-dataclass-derived hash over both fields (there is no
  behavior in this chapter that depends on hash collisions between
  different-x same-height states -- `posWithCoins` membership checks use
  `.contains()` which is `equals()`-based, i.e. `(height,xPos)` both
  matter there, so a correct Python `__eq__`/`__hash__` over both fields
  is required and safe).
* `JumperParameters` -- record: `maxHeight, maxPos, rewardCoin,
  rewardNotCoin, rewardFail, posWithCoins: List<StateJumper>`. Note
  `maxHeight` is stored but **never read** by `EnvironmentJumper` (only
  `maxPos` gates termination) -- vestigial field, safe to keep for
  structural parity or drop, doesn't affect behavior either way.
* `EnvironmentJumper.step(state, action)`:
  * `nextState`: **special case** -- if `state.height==0 && state.xPos>0`
    (i.e. already on the ground past the start), the next state is
    `createNextSameHeight()` **regardless of the action taken** (height
    stays 0, x advances by 1) -- this means once you've fallen back to
    ground level, the environment silently ignores further actions and
    just walks forward at height 0. Otherwise, `createNext(action)`
    (normal height+delta, x+1) applies.
  * `isFail`: `state.height > 0 && action == n` -- i.e. choosing "no
    move" (`n`) while airborne (height > 0) is a fall/fail, evaluated
    against the **pre-step** state and the action, not the resulting
    state.
  * `isTerminal`: `newState.xPos == maxPos || isFail`.
  * `reward = (coin? rewardCoin : rewardNotCoin) + (isFail ? rewardFail :
    0)` -- coin/non-coin reward is checked against `newState`
    membership in `posWithCoins`; both terms can apply simultaneously in
    principle (a fail step could in theory also land on a coin square,
    though with `maxPos=3` and 3 coin squares `(1,1),(2,2),(3,3)` and
    fail requiring height>0+action=n which keeps xPos the same as before
    -- actually re-reading `nextState`, on a normal (non-ground-level)
    step `xPos` always increments regardless of action, so a fail step
    CAN coincide with landing on a coin square if the resulting
    `(height, xPos)` happens to match one of the 3 listed coin cells;
    preserve the additive combination exactly, do not treat isFail as
    mutually exclusive with coin reward).

### CHAPTER -- implem/lane_change (`chapters.ch13.implem.lane_change`)

* `ActionLane` -- enum `NEG(-0.035), ZERO(0), POS(+0.035)` (steering
  angle in radians). `actions()` = fixed 3-element list in this order.
* `StateLane` -- `(x, y, headingAngleDot, headingAngle, time)`, all
  doubles. `of(x,y,headingAngleDot,headingAngle)` = time defaults to 0;
  `ofWithTime(...)` = explicit time. `copy()` = value copy. **`equals`
  deliberately skips `time`** (only `x, y, headingAngle` compared) and
  **`headingAngleDot` is also excluded from equals** despite being a
  constructor field -- both are excluded from `hashCode` too (`hashCode`
  only hashes `x, y, headingAngle`). This asymmetry is used nowhere
  behaviorally in this chapter's shipped code (no state deduplication or
  set-membership relies on `StateLane` equality that this analysis
  found) -- flagged for completeness but likely safe to use a normal
  full-field Python dataclass equality/hash, since no test or runner
  depends on the Java partial-equality behavior specifically for
  `StateLane` (unlike `StateJumper.posWithCoins`, which genuinely needs
  correct `(height,xPos)` equality).
* `LaneChangeParameters` -- record: `wheelBase, speed (m/s), timeMax (s),
  yPosDesired (m), yPosDesiredMargin (m), yPosDitch (m), rFail,
  rChangeSteering, rCorrectYPos, timeStep`.
  `isDesiredYPositionReached(newState)` = `|newState.y - yPosDesired| <
  yPosDesiredMargin` (via `isEqualDoubles`, strict `<`, see `## 4` for the
  new small core helper this needs).
* `EnvironmentLane.step(state, action)` -- **bicycle/kinematic model,
  explicit forward Euler integration** (not symplectic -- unlike chapter
  12's pendulum, both position and heading are advanced using
  values computed within the SAME step, see exact order below):
  1. `headingAngleDot = speed/wheelBase * tan(action.steeringAngle)`
     (computed fresh from the CURRENT state's speed/wheelBase constants
     and the action -- note `speed` and `wheelBase` are environment
     PARAMETERS, i.e. constant every step, not state variables: this is
     a constant-speed, constant-wheelbase kinematic bicycle model, only
     heading/position evolve);
  2. `headingAngle = state.headingAngle + headingAngleDot * dt` (new
     heading uses the JUST-COMPUTED `headingAngleDot`, forward Euler on
     heading);
  3. `xDot = speed*cos(headingAngle); yDot = speed*sin(headingAngle)`
     (velocity components computed from the **new** heading angle, i.e.
     already-updated heading feeds position integration this same step
     -- a semi-implicit-style ordering, similar in spirit to chapter 12's
     "symplectic" pendulum integrator, though the source doesn't use that
     term here);
  4. `x = state.x + xDot*dt; y = state.y + yDot*dt; time = state.time +
     dt`.
  * `isFail(newState)` = `newState.y > 0 || newState.y < yPosDitch` --
    i.e. the car must stay strictly within `[yPosDitch, 0]` (y=0 is the
    starting lane's y, and increasing y is presumably "back into the
    original lane / off the far side" while `yPosDitch` (negative) is
    the ditch on the other side) -- **checked against the NEW state
    only**, single-sided.
  * `isTerminal(newState, isFail)` = `newState.time >= timeMax || isFail`
    -- running out the clock is a normal (non-fail) terminal condition,
    exactly analogous to chapter 12's pendulum.
  * `calculateReward(isFail, oldState, newState)`:
    `rewardHeadingDotChange = isSameHeadingTimeDerivate(old,new) ? 0 :
    rChangeSteering` -- i.e. **penalize any (even the tiniest,
    non-`isEqualDoubles`-tolerance) CHANGE in heading-angle-derivative
    between old and new state** -- since `headingAngleDot` is
    recomputed fresh every step from the chosen action (not carried
    forward, see `nextState` step 1 above), this is really "penalize
    choosing a different steering action than implied by the state's
    PREVIOUS `headingAngleDot`" -- a proxy for "penalize changing the
    steering angle", exactly as the source comment says (`## 6` for
    the exact tolerance detail). `+ rewardCorrectYPos = isDesiredYPositionReached(newState) ?
    rCorrectYPos : 0` (bonus for landing within margin of the target
    lane). `+ rewardFail = isFail ? rFail : 0`. All three terms are
    **additive and independent** (unlike jumper's fail/coin interaction
    note above, these can genuinely all combine, e.g. a state can
    simultaneously change heading AND be near-target AND (if the target
    itself were near the ditch) fail -- though with the shipped
    parameters `yPosDesired=-3, yPosDitch=-5, margin=0.5` those two
    conditions can't both trigger for the same cell since the target
    band `[-3.5,-2.5]` is well clear of the ditch trigger `y<-5`).

### FACTORY (`chapters.ch13.factory.jumper`, `.lane_change`)

* **jumper**:
  * `JumperParametersFactory.produce()` -- `maxHeight=3, maxPos=3,
    rewardCoin=1.0, rewardNotCoin=0.0, rewardFail=-10.0, posWithCoins=
    [(1,1),(2,2),(3,3)]` (the diagonal -- coins sit exactly on the
    "climb one unit of height per unit of x" line).
  * `FactorySearcherParametersJumper.test()` -- `uctExploration=1.0,
    maxTreeDepth=5, maxDepth=500, maxIterations=100,
    discountNormal=1.0, learningRateNormal=1.0, discountDefensive=0.5,
    learningRateDefensive=0.1`. `.runner(maxIterations, runnerSettings)`
    overrides `maxIterations`, `uctExploration`,
    `discountDefensive`, `learningRateDefensive` on top of `test()`
    (discount/learningRate-**normal** stay fixed at `test()`'s
    `1.0/1.0` in every runner configuration actually shipped).
  * `FactoryNameFunctionJumper.rand3DigitClimber` -- random int in
    `[0,999)` as a string (node name).
  * `FactoryRolloutPolicyJumper.rolloutPolicy` -- uniform-random over
    `ActionJumper.actions()` (2 actions, i.e. true 50/50 random rollout
    for jumper -- unlike lane_change's biased rollout, see below).
  * `FactoryTreeJumper.onlyRoot()` -- synthetic root node: name="root",
    parent=null, `Experience.noTerm(null, null, 0,
    StateJumper.zeroHeight())`, `actionsAvailable=ActionJumper.actions()`.
    `.tinyTree()` -- hand-builds a 2-level tree (root + one "up" child +
    one "n" child, both stepped once from the root's start state) without
    running any search -- used by `RunnerDotFileGenerator` and several
    tests (`TestTree`, `TestPath`, `TestSelector`, `TestExpander`,
    `TestSimulator`) as a fixed small fixture.
  * `FactoryDependenciesJumper.test()` / `.runner(maxIterations,
    runnerSettings)` -- both build `OuterDependencies` from the pieces
    above; `test()` uses `FactorySearcherParametersJumper.test()`
    directly, `.runner(...)` uses the overridden variant.
  * `RunnerSettings` -- tiny record `(uctExploration, discountDefensive,
    learningRateDefensive)`, used only by `RunnerSearcherJumper`'s
    `SETTING` enum map to bundle a few named exploration/backup presets
    (see `## 3`).
  * `FactoryExperienceList` -- **test-support only**, not used by any
    runner: builds 2-step hand-crafted experience lists from a given
    start node, one that ends normally (`up, up`) and one that ends in a
    fail (`up`, then `n` while airborne). Used only by
    `TestBackPropagator`.

* **lane_change**:
  * `LaneChangeParametersFactory.produce()` -- `wheelBase=2.5, speed=20
    (m/s), timeMax=3 (s), yPosDesired=-3, yPosDesiredMargin=0.5,
    yPosDitch=-5, rFail=-10, rChangeSteering=-1.0, rCorrectYPos=1,
    timeStep=0.25 (s)`.
  * `FactorySearcherSettingsLaneChange.test()` -- `uctExploration=10.0,
    maxTreeDepth=3*4+4=16 (comment: "4 steps per sec, max 3 sec"),
    maxDepth=500, maxIterations=50_000, discountNormal=1.0,
    learningRateNormal=1.0, discountDefensive=0.5,
    learningRateDefensive=0.1`. `.animation()` -- identical except
    `maxIterations=5_000` (an order of magnitude fewer, presumably to
    keep the live animation responsive).
  * `FactoryNameFunctionLaneChange.rand5DigitLane` -- random int in
    `[0,99999)` as a string.
  * `FactoryRolloutPolicyLaneChange` -- **two named policies**: `random`
    (uniform over the 3 actions) and **`zeroOrRandom`** (80% chance of
    `ActionLane.ZERO`, else falls back to `random` -- so effectively 80%
    ZERO, ~6.67% each of NEG/POS). **`zeroOrRandom` is the one actually
    used by every factory/runner** (`FactoryDependenciesLaneChange`
    always wires `zeroOrRandom`, never plain `random`) -- i.e. rollouts
    are heavily biased toward "go straight", not uniform-random, which
    matters for how the simulation phase behaves/terminates.
  * `FactoryTreeLaneChange.onlyRoot()` -- synthetic root:
    `Experience.noTerm(null, null, 0, StateLane.of(0,0,0,0))`,
    `actionsAvailable=ActionLane.actions()`.
  * `FactoryDependenciesLaneChange.laneTest()` / `.runner()` (=
    `laneTest()` unchanged, just a differently-named alias for the
    runner's use) / `.animation()` -- build `OuterDependencies` from the
    above; `.animation()` uses `FactorySearcherSettingsLaneChange
    .animation()` instead of `.test()`, otherwise identical wiring.

### PLOTTING (`chapters.ch13.plotting.DotFileGenerator`)

See `## 8`.

### ANIMATION (`chapters.ch13.animation`) -- out of scope

`AnimationLaneChange<S,A>` + `LaneChangeParams` -- a live Swing/JFreeChart
animation (car + lane mid-lines rendered as line segments, a per-step data
table, and a per-iteration heat map of node values by tree depth), built
on `core.animation` (`AnimationKit`, `GfxComponentFactory`, `HeatMapCharts`,
`GraphicsDto`, `LineSegment`, `DelayIntervalFunction`, ...) and
`core.foundation.config.AnimationConfig`. Per `CLAUDE.md` ("Animations are
not required") and the established pattern from every prior chapter with
a `*Animation` Java runner (4, 6, 10, 11, 12 -- none got a Python
animation port), **do not translate** `chapters.ch13.animation` or
`RunnerSearcherLaneAnimation`. `Searcher.search(root)` (no-animation
overload) already exists in Java as the natural non-animated entry point,
and per `## 1` it should simply BE the only `search` signature in Python
(no animation parameter, no `AnimationLaneChange.empty()` stand-in
needed).

### TEST (`src/test/java/chapters/ch13`)

See `## 7`.

## 3. Runnable examples

* **`RunnerSearcherJumper`** (`src/run/java/ch13`) -- **best entry point**
  (small, discrete, readable tree). Picks one `(NOFITERATIONS, SETTING)`
  pair from small hand-written enum maps (`TEST_SETUP`, currently
  `(HUNDRED, HIGHEXP_NOTDEFBACKUP)` = 100 iterations,
  `RunnerSettings(uctExploration=10, discountDefensive=1.0,
  learningRateDefensive=1.0)` -- note `HIGHEXP_NOTDEFBACKUP`'s
  "not-defensive" name is a bit misleading: it just sets the defensive
  discount/learning-rate to the SAME values as normal (1.0/1.0), it
  doesn't disable the defensive-backup CODE PATH, which still triggers
  whenever `isAnyFail()` is true -- it just becomes numerically identical
  to a normal backup in that preset). Builds dependencies via
  `FactoryDependenciesJumper.runner(...)`, runs the searcher from a fresh
  root (`FactoryTreeJumper.onlyRoot()`), logs elapsed time, extracts the
  optimal path (`OptimalPathExtractor`), writes a `.dot` file (path from
  `ConfigFactory.pathPicsConfig().ch13()`, filename encodes the chosen
  iteration/setting enum names), prints the tree (`toString()`) and the
  `dot -Tpng ...` command to render it. **No matplotlib/XChart plotting**
  -- output is purely the `.dot` file + console text.
* **`RunnerSearcherLane`** -- `lane_change` scenario via
  `FactoryDependenciesLaneChange.runner()` (= 50,000-iteration `test()`
  settings), same search/extract/dot-file flow (max plotted tree depth
  capped at `MAX_DEPTH_IN_PLOT=2` for the `.dot` file specifically -- the
  full search still runs to 50,000 iterations, only the exported graph is
  depth-limited to stay readable), THEN plots two XY charts from the
  extracted optimal path's nodes: steering angle (deg, from each node's
  action) + heading angle (deg, from each node's state) on one chart,
  y-position (m) on another, both vs. time in **milliseconds** (x =
  `0, timeStep*1000, 2*timeStep*1000, ...`, i.e. index * `timeStep`
  converted to ms, NOT each node's actual recorded `state.time()` field
  -- an evenly-spaced synthetic x-axis derived from `timeStep`, matching
  the number of extracted path nodes). Uses `core.plotting_core`
  (`ManyLinesChartCreator`, `ChartSaver`, `PlotSettings`) -- generic XY
  chart layer, maps directly to matplotlib.
* **`RunnerSearcherLaneAnimation`** -- same `lane_change` setup but via
  `FactoryDependenciesLaneChange.animation()` (5,000 iterations) and
  `Searcher.search(root, AnimationLaneChange.create(cfg))` instead of the
  plain no-animation overload. **Out of scope for translation** (`## 2`).
* **`RunnerDotFileGenerator`** -- **no search at all**: builds
  `FactoryTreeJumper.tinyTree()` (the hand-constructed 2-child fixture),
  marks the first child as the "best path" (`bestPath = [root's first
  child]`, hard-coded index `0`, not derived from `OptimalPathExtractor`),
  writes the `.dot` file. Purpose: demonstrate/inspect `DotFileGenerator`'s
  output format in isolation from the search algorithm -- a reasonable,
  small Python runner to keep for parity (useful smoke test of the dot
  generator alone, small workload, no training).

## 4. Required core dependencies

### Already translated in Python (`src/core`), directly reusable

* `core/gadget/math/scaler_linear.py` (`ScalerLinear`) -- **already
  exists** (added during the chapter 12 translation, despite chapter 12's
  own analysis flagging it as missing at the time -- it has since been
  added). Used in this chapter only by the (out-of-scope) animation's
  heat-map value scaling, so **not actually needed for the chapter 13
  Python port** unless a Python heat-map diagnostic is added later as new
  behavior (not required, see `## 9`/`## 10`).
* `core/util/math_util.py` (`discounted_sum`) -- matches
  `MyRewardListUtils.discountedSum` exactly (`sum(v[i] * gamma**i for i,
  v in enumerate(values))`), reusable as one building block for the new
  reward-list helper below, though `PathInfo.returns()`/
  `returnForPosInPath()` need the element-wise + suffix-sum variants,
  not just the scalar dot product `discounted_sum` already provides.
* Python's built-in `random` module -- no dedicated `RandUtil` port
  exists anywhere in `src/core` (confirmed: no prior chapter ported
  `core.foundation.util.rand.RandUtil` as a standalone module; every
  translated chapter calls `random.random()` / `random.randint(...)`
  directly, matching the project's established "no seeding, no core RNG
  wrapper" pattern). Use `random.randrange(len(actions))` /
  `random.random()` inline in the Python `Expander`, rollout-policy
  factories, and node-name functions -- no new core module needed.

### Missing / needs a small new-core addition

* **`core.learningutils.MyRewardListUtils`** -- **no Python port exists
  at all** (`src/core/learningutils/` doesn't exist as a directory; only
  `src/core/learninggadgets/` -- a DIFFERENT Java package,
  `core.learninggadgets`, already ported for learning-rate-decay helpers
  -- exists). This is chapter 13's first real need for it. Only two of
  its five Java methods are actually exercised by chapter 13's production
  code path (`PathInfo.returns`/`returnForPosInPath`):
  `discountedElements(rewards, discount)` (element-wise `reward[i] *
  discount**i`, 0-indexed from the start of whatever list is passed in --
  reusable almost verbatim from a one-line Python list comprehension) and
  `getReturns(rewardsDiscounted)` (reverse/suffix cumulative sum).
  `discountedSum` is a duplicate of the already-ported
  `math_util.discounted_sum` (reuse, don't re-add); `cumulativeSum` and
  `discountedElementsReverse` are not used anywhere in chapter 13 (safe
  to omit, or add only if wanted for structural parity -- optional).
  Recommend: `src/core/learningutils/reward_list_utils.py` with
  `discounted_elements(rewards, discount) -> list[float]` and
  `get_returns(discounted_rewards) -> list[float]`, matching the Java
  package name mapping (`core.learningutils` -> `core/learningutils`,
  parallel to the existing `core.learninggadgets` ->
  `core/learninggadgets` mapping already in place) rather than folding it
  into `core/learninggadgets` or `core/util/math_util.py` (keep the
  Java/Python package correspondence clear per `CLAUDE.md`).
* **`core.foundation.util.math.MathUtil.isEqualDoubles(a, b, delta)`** --
  simple absolute-tolerance equality (`abs(a-b) < delta`, **strict**
  less-than). No Python equivalent currently exists in `math_util.py`
  (only `sigmoid`, `clip`, `discounted_sum` are there so far), and this
  specific Java helper is used only by this chapter's `EnvironmentLane`
  and `LaneChangeParameters` (2 call sites) -- but it is a `core.foundation
  .util.math` class (the same Java package `math_util.py` already mirrors),
  so add a small `is_equal_doubles(a, b, delta) -> bool` (or a more
  idiomatic name like `is_close`, being careful NOT to silently swap in
  `math.isclose`'s relative-tolerance-by-default semantics, which differ
  from Java's pure absolute-delta check) to the existing
  `core/util/math_util.py` rather than inlining `abs(a-b) < delta` twice
  in chapter-local code, consistent with `CLAUDE.md`'s "do not duplicate
  shared core functionality" and the same file `ScalerLinear`/`clip` etc.
  already live in.
* Java-only, no Python equivalent needed (established pattern from every
  prior chapter): `core.foundation.gadget.timer.CpuTimer` -- if an
  elapsed-time log is wanted in the Python runners (`Searcher.log_time()`
  equivalent), just use `time.perf_counter()` inline in the runner or
  `Searcher`, no core module (no prior Python chapter has ported
  `CpuTimer`, per chapter 12's analysis too); `core.foundation.util.cond
  .ConditionalsUtil.executeIfTrue` -- trivial (`if cond: fn()`), inline
  as a plain Python `if`, do not port; `core.foundation.util.collections
  .ListUtil.merge`/`sumList` -- plain list concatenation (`a + b`) /
  builtin `sum()`, no port needed; `core.foundation.config.*`
  (`ConfigFactory.pathPicsConfig()`, `PlotConfig`) and `core.plotting_core
  .*` (`ChartSaver`, `ManyLinesChartCreator`, `PlotSettings`) -- per the
  pattern established since chapter 10/12, Python runners use
  `plt.savefig(...)`/`plt.show()` directly with a plain local output path
  (e.g. `pathlib.Path("pictures/ch13")`) instead of a config/path-resolution
  layer; `core.animation.*` -- out of scope, `## 2`.

## 5. Architecture / dependency flow

```
run (RunnerSearcherJumper / RunnerSearcherLane / RunnerDotFileGenerator)
  -> factory.jumper.FactoryDependenciesJumper / factory.lane_change.FactoryDependenciesLaneChange
     -> factory.*.FactorySearcherParametersJumper / FactorySearcherSettingsLaneChange
     -> factory.*.JumperParametersFactory / LaneChangeParametersFactory
     -> implem.jumper.EnvironmentJumper / implem.lane_change.EnvironmentLane
     -> factory.*.FactoryNameFunctionJumper / FactoryNameFunctionLaneChange (node naming)
     -> factory.*.FactoryRolloutPolicyJumper / FactoryRolloutPolicyLaneChange (simulation policy)
  -> domain.searcher.core.Searcher.of(outer_dependencies)
     -> domain.searcher.core.SearchWorkers (Selector, Expander, Simulator, BackPropagator)
  -> domain.tree.Node (root, e.g. factory.*.FactoryTreeJumper/FactoryTreeLaneChange.onlyRoot())
  -> searcher.search(root)
       loop maxIterations times:
         traverse (Selector, UCT)        -> expand (Expander, random untried action)
         -> simulate (Simulator, rollout policy) -> backpropagate (BackPropagator)
     -> mutates domain.tree.Tree in place, returns it
  -> domain.searcher.path.OptimalPathExtractor.extract(root)  (greedy UCT walk, no exploration)
  -> plotting.DotFileGenerator (write .dot file)  and/or  core.plotting_core-style matplotlib XY charts
     (RunnerSearcherLane only: steering/heading angle + y position along the optimal path)
```

Both scenarios (jumper, lane_change) share the ENTIRE `domain` layer
unchanged -- only `implem.*` (state/action/environment/parameters) and
`factory.*` (dependency assembly) differ per scenario, exactly as the
generic-engine-plus-two-plugins design intends.

## 6. Behavior that must be preserved

* **State vs. next state**: `Node`/`NodeInfo.state()` reads
  `experience.stateNew()` -- a tree node's "state" is always the
  post-transition state (the state you'd be IN after taking that node's
  action from its parent), never the pre-transition state. Same for
  `Experience` throughout -- `state` is where the action was taken FROM,
  `stateNew` is the result.
* **Reward timing**: each node/experience's `reward` is the single-step
  reward from taking that ONE action (`environment.step`'s returned
  reward), computed inside `step()` from the new state (both scenarios'
  `calcReward`/`calculateReward` primarily inspect `newState`, with
  jumper also using the pre-step `state`/`action` for the fail check and
  lane_change comparing old vs. new `headingAngleDot` for the
  steering-change penalty). No accumulation/return computation happens
  inside the environment itself -- that's entirely `PathInfo`'s job.
* **The two different "return" formulas -- the single most important
  detail to preserve exactly** (`## 2`'s `PathInfo` entry has the full
  derivation): `PathInfo.returns(discount)` (used by `BackPropagator`,
  i.e. what ACTUALLY drives every node-value update in the real search)
  computes `rewardsDiscounted[i] = reward[i] * discount**i` using the
  ABSOLUTE index `i` within the combined tree+simulation reward list,
  then takes the reverse/suffix cumulative sum. This means a node at
  path-position `i` gets `sum_{j>=i} reward[j] * discount**j`, which
  equals `discount**i * (sum_{j>=i} reward[j] * discount**(j-i))` --
  i.e. it is the "textbook" position-relative discounted return
  ADDITIONALLY multiplied by `discount**i`. With `discount=1.0` (every
  shipped "normal" backup regime) this extra factor is invisible
  (`1**i == 1`), but with `discount=0.5` (every shipped "defensive"
  backup regime, triggered whenever the path contains any fail) it means
  **nodes deeper in the path get their backed-up value shrunk by an
  additional `0.5**depth` on top of the usual future-discounting** -- a
  real, intentional-or-not asymmetry between `returns()` (production) and
  `returnForPosInPath()` (test-only, correctly position-relative, see
  `## 2`). Reproduce `returns()`'s exact absolute-indexing formula for
  `BackPropagator`; do not "fix" it to be position-relative even though
  `returnForPosInPath` shows the author clearly also knows how to write
  the position-relative version.
* **Update ordering inside one MCTS iteration** (`Searcher.search`'s loop
  body, `## 2`'s `Searcher` entry has the full step list): clear path,
  push root -> traverse via UCT while non-terminal & all-actions-tried &
  below `maxTreeDepth` -> conditionally expand (one random untried
  action) if expandable & still below `maxTreeDepth` -> conditionally
  simulate (rollout to terminal/`maxDepth`) if the just-reached node is
  non-terminal -> **backpropagate unconditionally every iteration**
  (even iterations where expand/simulate were both skipped because
  traversal alone already hit a terminal node) -- do not skip backprop in
  that case, it still updates the traversed tree nodes' statistics from
  whatever reward they already carried.
* **Two depth caps, two different things measured** (`## 2`'s
  `SearcherParameters` entry): `maxTreeDepth` gates tree
  traversal/expansion, measured in **tree-node count on the path so
  far**; `maxDepth` gates simulation length, measured starting from
  the SAME tree-length counter but incremented once per SIMULATED step
  (i.e. simulation depth is continuous with tree depth, not restarted at
  0) -- preserve both caps and their exact counters, do not conflate them
  into one "max depth" parameter.
* **Defensive vs. normal backup selection**: `isAnyFail()` checks BOTH
  the tree-node portion of the path (`n.info().isFail()` for each
  traversed/expanded node) AND the simulation portion
  (`Experience.isFail` for each rollout step) -- a fail ANYWHERE in
  either phase of the current iteration's path triggers the defensive
  (lower discount, lower learning rate) regime for that iteration's ENTIRE
  backprop, not just for the nodes downstream of the fail.
* **Rollout policy is per-scenario and NOT always uniform-random**:
  jumper's shipped rollout policy is genuinely uniform-random over its 2
  actions; lane_change's shipped rollout policy
  (`zeroOrRandom`, used everywhere lane_change dependencies are built) is
  **80% "steer straight" (ZERO), only 20% split between NEG/POS** -- this
  materially biases what the simulation phase explores and must be
  reproduced exactly, not replaced with a "simpler" uniform rollout.
* **Node naming must stay unique-ish**: name functions are random
  3-digit (jumper) / 5-digit (lane_change) strings; `Node.equals`/
  `hashCode` depend on `(name, experience)`, and Graphviz node IDs in
  `DotFileGenerator` are built directly from `node.info().name()` --
  preserve the random-string-naming approach (not e.g. a deterministic
  counter) since it is what the Java reference does, even though it
  carries a (accepted, negligible-at-these-iteration-counts) collision
  risk.
* **Terminal conditions**:
  * jumper -- terminal iff `newState.xPos == maxPos` (reached the far
    end) OR `isFail` (chose "no move" while airborne); reaching max
    position is not itself a failure even if height never reached
    `maxHeight`.
  * lane_change -- terminal iff `newState.time >= timeMax` (ran out the
    clock) OR `isFail` (`y` outside `[yPosDitch, 0]`); running out the
    clock is not a failure.
  * In BOTH scenarios, `isExpandable()`/`isSimulate()` on a `Node` are the
    exact same condition (`!isTerminal()`) -- a terminal node is never
    expanded and never simulated from.
* **Random-number handling**: every source of randomness in this chapter
  (`Expander`'s untried-action pick, both rollout policies, both
  node-naming functions) is **unseeded** (`Math.random()`-backed
  `RandUtil`), matching this Python port's established "no seeding"
  convention -- use plain `random.random()`/`random.randrange(...)`
  directly, no seeded `random.Random` instance needed anywhere in this
  chapter (unlike chapter 12's bandit trainer, which DID seed one RNG --
  chapter 13 has no equivalent seeded-determinism requirement anywhere in
  the Java source).
* **Episode/iteration reset logic**: there is no "episode" concept
  separate from a single MCTS iteration in this chapter -- each of the
  `maxIterations` loop passes reuses the SAME `Path`/`Variables` object,
  explicitly `reset()` (clears both node and simulation lists) at the
  start of every iteration, and the SAME root `Node`/`Tree` persists and
  grows across all iterations (this is standard MCTS: the tree is the
  accumulated state across iterations, not reset per iteration -- only
  the per-iteration `Path` is reset).

## 7. Existing Java tests

`src/test/java/chapters/ch13/` (11 files, no `@Disabled` tests found in
this chapter -- unlike chapter 12's `TestTrainer`):

* `TestNode` -- constructor invariants (root has no action/parent, is
  root, has children list); `update()` sets `count=1,value=singleReturn`
  after one update, running-mean after two identical updates
  (`learningRate=1.0` -- verifies the plain-arithmetic-mean case of
  `Statistics.update`); `addChild` -- child count, `isAllActionsTried`
  false with 1/2 actions tried, `isLeaf` true, parent's own count/value/
  reward untouched by adding a child, `isChildPresent`/`valueChild`/
  `nonTriedActions` all correct for a partially-expanded 2-action root;
  `addTwoChildren` -- `isAllActionsTried` true, `isLeaf` false,
  `nonTriedActions` empty.
* `TestTree` -- `FactoryTreeJumper.tinyTree()` (1 root + 2 children) has
  `numberOfNodes()==3, depth()==2` -- the key ground-truth test for
  `TreeInfo`'s (slightly non-obvious) counting recursion, see `## 2`'s
  caution about not "simplifying" that recursion without re-verifying
  against this test.
* `TestPath` -- fixture: root -> one tree child -> 2 simulated
  experiences (both action `up`, second one landing exactly at
  `maxPos`/terminal). Asserts `length()==4`, `lengthNodesSimulation()==2`,
  `rewardsTreeAndSimulation().size()==4`,
  `returnForPosInPath(0, discount=1.0)==3` (sum of the 4 rewards along
  this specific fixture, at discount=1 so the absolute-vs-relative
  indexing distinction from `## 6` doesn't show up here -- **a Python
  test asserting the SAME formula at `discount != 1.0` would be a
  genuinely useful new behavioral test to add**, since no existing Java
  test distinguishes `returns()` from `returnForPosInPath()` numerically
  at a fractional discount), `isAnyTerminalInTree()==false`,
  `isAnyTerminalInSimulation()==true`.
* `TestSelector` -- UCT correctness: higher-value child wins regardless
  of index (`childZeroHigherValue`/`childOneHigherValue`); with all
  counts/values at 0, either child is an acceptable pick (both hit the
  `+inf` unvisited branch, order is whichever the map iteration returns);
  same-value-same-count -- either child acceptable; **same value,
  different counts (`childsSameValuesChild0MoreCounts_thenSelect1`)** --
  the LOWER-count child (child 1, still at 0 visits after child 0 got 2
  updates of value 0 each) must be selected, confirming the
  exploration-bonus term (`uctExploration * sqrt(log(parentCount)/
  childCount)`) correctly favors the less-visited child when mean values
  tie. Requires `tree.getRoot().update(1.0, 0)` first so `parentCount >
  0` (UCT's `log(parentCount)` would otherwise be undefined/`-inf` at
  `parentCount=0` -- a real precondition the Python port's `Selector`
  should also document/preserve, matching the Java
  `Preconditions.checkArgument(parentCount > 0, ...)` guard).
* `TestExpander` -- `expand(leafNode)` increases the leaf's child count
  by exactly 1, the new node's parent is the leaf, the new node is itself
  a leaf (0 children of its own), its action is one of the 2 valid jumper
  actions, and total tree node count increases by exactly 1.
* `TestSimulator` -- `testOneSimulation`: path length before=2 (root +
  one existing child, per the `tinyTree` fixture), after one
  `simulate()` call the path length is either 3 or 4 (simulation can end
  in 1 step if the rollout picks the fail-triggering action directly, or
  continue for 2 steps otherwise -- confirms simulation correctly
  terminates early on a fail). `testManySimulations`: over 100 repeated
  simulate() calls from the same start node, the SET of distinct
  `returnForPosInPath(0, discount=1.0)` values collected has size > 2,
  i.e. simulation outcomes are genuinely stochastic/varied (a coarse but
  real randomness sanity check worth porting).
* `TestBackPropagator` -- fixture: 2 hand-built `Path`s (via
  `FactoryExperienceList`) sharing the same `(root, child)` tree-node
  prefix but different simulation tails, one ending non-fail
  (`up, up`, i.e. reaches max height without falling) and one ending in
  a fail (`up`, then `n` while airborne). `givenSimulationExperience
  EndingInNonFail_thenCorrect`: `update()` returns `isDefensiveBackup=
  false`, all tree-node values start at 0, after update all `nodes()`
  have SOME value in them, and `valuesAfter` contains `3.0` (the exact
  expected non-discounted return for this specific fixture's reward
  sequence -- worth reproducing exactly as a numeric ground-truth check
  in the Python port, not just a "some values changed" smoke test).
  `givenSimulationExperienceEndingInFail_thenCorrect`: `isDefensiveBackup=
  true`, values after do NOT contain the same `3.0` value (defensive
  backup's different discount/learning-rate combo produces different
  numbers for the SAME underlying reward SHAPE due to the fail).
  `bothFailAndNonFailBackup`: running the fail-path update THEN the
  non-fail-path update on top (both share the same root+child prefix, so
  this exercises `Statistics.update`'s running-mean accumulation across
  two DIFFERENT return values landing on the SAME nodes) leaves all tree
  values strictly positive.
* `TestEnvironmentJumper` -- `up` from height 0: height 1, not fail, not
  terminal, reward=`rewardCoin` (since `(1,1)` is a coin cell and the
  resulting state IS `(height=1,xPos=1)` given the fixture starts at
  `StateJumper.ofHeight(0)` = `(0,0)` then steps `up` -> `(1,1)`, exactly
  the coin diagonal); `n` from height 1: **stays** at height 1 (per the
  ground-level special-case NOT applying here since height!=0), IS fail,
  IS terminal, reward = `rewardCoin + rewardFail` (both apply --
  confirms the additive-not-exclusive combination noted in `## 2`); `n`
  from height 0 (the ground-level special case): stays height 0, no fail
  no terminal (confirms `nextState`'s "ignore the action, stay at height
  0" branch is NOT itself a fail condition -- only height>0 + action=n
  is), reward != `rewardFail`; `up` from `(maxHeight-1, maxHeight-1)` =
  `(2,2)` reaching `(3,3)`: terminal (hit `maxPos`), not fail, reward =
  `rewardCoin` (since `(3,3)` is also a coin cell).
* `TestEnvironmentLane` -- `POS` from `(0,0,0,0)` changes state and
  advances time; `POS` then `ZERO` (heading has already changed from POS,
  so the NEXT step's `headingAngleDot` from `ZERO` differs from the
  state's carried-over dot, triggering the steering-change penalty
  indirectly via a fail-position check) -- asserts `isFail` true (this
  specific 2-step trajectory drives `y` out of bounds, confirming the
  physics integration + fail check work together correctly, not just in
  isolation); starting at `time=10` (already past `timeMax=3`), one more
  step is terminal (confirms the "ran out the clock" path, independent of
  `isFail`); `NEG` from the zero state has `reward ==
  parameters.rChangeSteering()` exactly (confirms the very first steering
  action, which necessarily changes `headingAngleDot` from the initial
  `0`, is penalized, with no other reward term active yet); a 7-action
  sequence (3x NEG, 3x POS, 1x ZERO) ends with `y < 0` and
  `reward == rCorrectYPos + rChangeSteering` (both bonus AND
  change-penalty active simultaneously on the final step -- a genuine
  positive-reward-plus-penalty combination, worth reproducing exactly, not
  simplifying to "pick one"); an 8-action sequence (3x NEG then 5x ZERO)
  drives `y` below `yPosDitch`, ending with `reward == rFail` exactly
  (fail dominates -- no change-penalty or position-bonus term is added on
  that specific final step in this fixture, i.e. the additive combination
  from `## 2` doesn't always produce 3 nonzero terms, it depends on the
  actual trajectory).
* `TestSearcherJumper` -- runs the FULL search via
  `FactoryDependenciesJumper.test()` (100 iterations, per `## 4`'s
  `test()` settings), asserts the resulting tree has MORE than 5 nodes,
  and that the LAST node on the extracted optimal path has `height==3`
  (i.e. the search successfully finds a path that climbs to `maxHeight`)
  -- an end-to-end correctness smoke test that is genuinely worth
  reproducing in Python (it's the strongest single confirmation that the
  whole select/expand/simulate/backprop loop actually converges to a
  sensible policy for this scenario, not just that individual pieces work
  in isolation). Also exercises `DotFileGenerator` as a side effect
  (writes a `.dot` file during the test) -- the Python port's equivalent
  test can keep or drop the file-writing side effect, but the
  tree-size/best-path assertions are the behaviorally meaningful part.
* `TestSearcherLane` -- same idea for `lane_change`
  (`FactoryDependenciesLaneChange.laneTest()`, 50,000 iterations --
  **this is a genuinely large workload for a unit test**, worth flagging
  for `python-test-writer`/`python-fixer`: a literal port would run
  50,000 MCTS iterations of a hand-rolled Python loop per test
  invocation, which will be dramatically slower than the JIT-compiled
  Java equivalent; consider a reduced-iteration-count Python-specific
  test variant that still exercises the same "resulting best path reaches
  near the target y" assertion, documenting the deliberate deviation from
  the Java iteration count for test-suite runtime reasons -- this is
  exactly the kind of test-workload judgment call `CLAUDE.md`'s "Runner
  smoke tests should use small workloads where practical" already
  anticokerages for RUNNERS, and the same practical concern applies here to
  this particular TEST). Asserts tree size > 5 and the optimal path's
  final node has `y` within `0.5` of `-3.0` (the target `yPosDesired`) --
  confirms the search actually learns to steer toward the desired lane
  position.

No Java test exists for: `Searcher.search()`'s overall loop structure in
isolation from a full scenario (only exercised end-to-end via
`TestSearcherJumper`/`TestSearcherLane`); `OptimalPathExtractor` in
isolation (only exercised indirectly via the two `TestSearcher*` tests
and via `RunnerDotFileGenerator`'s hard-coded best-path index, which
isn't even produced by the real extractor); `DotFileGenerator`'s actual
`.dot` text output/format (no test asserts on the generated string
content, only that runners/tests successfully write a file without
throwing); `TreeInfo.nodesAtDepth`/`minValue`/`maxValue`/
`numberOfNodesMaxAnyDepth` (all animation-only in the shipped code, so
untested — reasonable to add small direct tests if a Python port keeps
these methods, since they are simple pure functions worth having ground
truth for even without a consumer). These are all good candidates for
new small Python behavioral tests per `CLAUDE.md`.

## 8. Plotting behavior

* **`DotFileGenerator`** (shared by all 3 non-animation runners) -- not
  a chart, a Graphviz **`.dot` text file** describing the whole search
  tree as a directed graph: one node per `Node`, labeled with its
  name/action and a `<count|value>` statistics pair (root labeled just
  `(name)` since it has no action); edges drawn parent->child, with
  edges belonging to the supplied "best path" list drawn THICK
  (penwidth 3) and all others thin (penwidth 1); a depth cutoff
  (`maxDepth`, default unlimited via `init()`, or explicit via
  `init(maxDepth)`) prunes the traversal so very large/deep trees (e.g.
  lane_change's 50,000-iteration tree) still produce a manageable graph
  file. **Semantic meaning**: this is a diagnostic visualization of the
  search tree's SHAPE and value landscape, not a training-curve or
  data-series chart -- translate as: build the same DOT-format string
  from a Python `Tree`/`Node` structure (or, if a more "Pythonic"
  visualization is preferred, an equivalent `networkx`/`graphviz`-Python
  rendering is acceptable AS LONG AS the same information -- node
  name/action/count/value labels, thick-vs-thin best-path edge
  distinction, depth cutoff -- is preserved; per `CLAUDE.md`, translate
  what the plot REPRESENTS, not the exact Java/XChart/Graphviz API). No
  actual PNG rendering happens in Java either (that's an external `dot`
  CLI invocation printed to console, not part of the code) -- the Python
  port doesn't need to shell out to Graphviz itself unless convenient;
  writing the `.dot` text file (or an equivalent Python graph object) is
  the behaviorally-required part.
* **`RunnerSearcherLane`'s XY charts** (the only actual line-chart
  plotting in this chapter) -- both charts plot the SAME extracted
  optimal-path nodes, x-axis = **"Time (ms)"** (a synthetic
  evenly-spaced axis derived from `index * timeStep * 1000`, NOT each
  node's own recorded `state.time()`):
  1. **Angles chart** -- 2 series, "steer" (each path node's action's
     steering angle, converted radians->degrees) and "heading" (each
     path node's resulting state's heading angle, converted
     radians->degrees), y-axis label "Angle (Deg)", legend shown
     (inside south-east). Shows how the chosen steering commands and the
     resulting heading evolve together along the best-found path.
  2. **Position chart** -- 1 series, "y" (each path node's resulting
     state's `y` position, already in meters, no conversion), y-axis
     label "Position (m)". Shows the lateral trajectory converging
     (or not) toward the target lane position along the best path.

  Both charts are small line plots over a short path (bounded by
  `maxTreeDepth=16` nodes at most, since the optimal path is a walk
  through TREE nodes only, capped by the tree-traversal depth limit) --
  translate directly to 2 matplotlib figures (or 2 axes on one figure),
  same series/labels/units/legend placement. This plotting depends only
  on generic XY line-chart infrastructure (`core.plotting_core`'s
  `ManyLinesChartCreator`/`ChartSaver`/`PlotSettings`), which every prior
  chapter's Python port already replaces with plain matplotlib calls --
  no NEW shared plotting infrastructure needs porting into `core` for
  this chapter.
* No error-band, heat-map, or per-episode progress-curve plotting exists
  in this chapter's non-animation code (heat-map-over-tree-depth is
  animation-only, see `## 2`) -- chapter 13's plotting footprint is
  small: one dot-graph export function + one small 2-chart XY plot.

## 9. Suggested Python files

Following `CLAUDE.md`'s structure and the pattern established by chapter
12 (`domain/<scenario>/...` split, `factory/` per scenario as
subpackages, `plotting/` at the chapter level):

```
src/chapters/ch13/
  __init__.py
  domain/
    __init__.py
    environment/
      __init__.py
      environment_i.py          # EnvironmentI protocol/ABC: step(state, action) -> StepReturnI
      step_return.py            # StepReturnI: (state_new, is_terminal, is_fail, reward)
      experience.py             # Experience: (state, action, reward, state_new, is_terminal, is_fail)
    tree/
      __init__.py
      node.py                   # Node (folds NodeInfo + Family in, see ## 2's Family note)
      statistics.py             # Statistics: count, value, update(learning_rate, single_return)
      tree.py                   # Tree + TreeInfo-equivalent query methods (depth, number_of_nodes, ...)
    searcher/
      __init__.py
      searcher_parameters.py    # SearcherParameters dataclass
      outer_dependencies.py     # OuterDependencies dataclass: settings, environment, name_fn, rollout_policy
      searcher.py                # Searcher.search(root) -- the main MCTS loop (no animation param, see ## 2)
      selector.py                # UCT selection
      expander.py                 # random-untried-action expansion
      simulator.py               # rollout/simulation
      back_propagator.py         # normal/defensive backup
      path.py                    # Path + PathInfo-equivalent (returns(), return_for_pos_in_path(), ...)
      optimal_path_extractor.py  # greedy best-path walk
  implem/
    __init__.py
    jumper/
      __init__.py
      action_jumper.py           # Enum: UP(+1), N(0)
      state_jumper.py            # StateJumper: height, x_pos (frozen dataclass, full equality)
      jumper_parameters.py
      environment_jumper.py
    lane_change/
      __init__.py
      action_lane.py             # Enum: NEG(-0.035), ZERO(0), POS(+0.035)
      state_lane.py               # StateLane: x, y, heading_angle_dot, heading_angle, time
      lane_change_parameters.py
      environment_lane.py
  factory/
    __init__.py
    jumper/
      __init__.py
      jumper_parameters_factory.py
      factory_searcher_parameters_jumper.py
      factory_name_function_jumper.py
      factory_rollout_policy_jumper.py
      factory_tree_jumper.py          # only_root(), tiny_tree()
      factory_dependencies_jumper.py
      runner_settings.py               # small dataclass for RunnerSearcherJumper's presets
      factory_experience_list.py      # test-support only, mirrors Java 1:1
    lane_change/
      __init__.py
      lane_change_parameters_factory.py
      factory_searcher_settings_lane_change.py
      factory_name_function_lane_change.py
      factory_rollout_policy_lane_change.py    # random + zero_or_random (zero_or_random is the one used)
      factory_tree_lane_change.py
      factory_dependencies_lane_change.py
  plotting/
    __init__.py
    dot_file_generator.py        # DOT-format tree export, or an equivalent graph-drawing function

run/ch13/
  __init__.py
  runner_searcher_jumper.py     # dot-file + console tree dump
  runner_searcher_lane.py        # dot-file + 2 XY charts (angles, y-position)
  runner_dot_file_generator.py   # tiny fixed-tree dot-file demo (no search)
  # no runner_searcher_lane_animation.py -- animation out of scope, see ## 2

tests/chapters/ch13/
  __init__.py
  test_node.py
  test_tree.py
  test_path.py
  test_selector.py
  test_expander.py
  test_simulator.py
  test_back_propagator.py
  test_environment_jumper.py
  test_environment_lane.py
  test_searcher_jumper.py
  test_searcher_lane.py         # reduced iteration count vs. Java's 50,000, see ## 7 -- document the deviation
  test_dot_file_generator.py    # NEW -- no Java test asserts on DOT text content, worth adding one, see ## 7

src/core/learningutils/         # NEW package -- see ## 4
  __init__.py
  reward_list_utils.py          # discounted_elements(), get_returns()

tests/core/learningutils/
  __init__.py
  test_reward_list_utils.py     # NEW, small, ground-truth the returns()-vs-return_for_pos formula distinction

src/core/util/math_util.py      # ADD is_equal_doubles(a, b, delta) to the existing file, see ## 4

tests/core/util/test_math_util.py   # extend existing tests with is_equal_doubles, if not already covered
```

`EnvironmentI` is a structural interface with one method -- in Python
this is most idiomatically a `typing.Protocol` (or simply duck-typed with
no explicit base class at all, since both `EnvironmentJumper` and
`EnvironmentLane` just need a `step(state, action) -> StepReturnI`
method and nothing calls `isinstance` against it anywhere in the Java
source) rather than an ABC with enforced inheritance -- either is fine,
prefer whichever is more consistent with how chapter 12's
`AgentPendulum`/similar duck-typed interfaces were handled.

## 10. Risks and ambiguities

* **The `returns()` vs. `returnForPosInPath()` absolute-vs-relative
  discounting distinction (`## 6`)** is the single most important
  numerical detail in this chapter and the easiest thing for a literal
  translation to get subtly wrong (e.g. by "simplifying" `returns()` to
  use relative indexing, matching the more intuitive
  `returnForPosInPath` formula, since no single existing Java test at a
  non-1.0 discount distinguishes them). Recommend `python-test-writer`
  add an explicit small test at `discount=0.5` comparing `returns()`'s
  per-position values against a hand-computed expectation that includes
  the extra `discount**i` factor, specifically to catch this class of
  regression before `chapter-converter`/`python-fixer` touches it.
* **`TestSearcherLane`'s 50,000-iteration workload** (`## 7`) -- a
  literal port will be much slower in pure Python than in JIT-compiled
  Java. Recommend deciding explicitly (rather than discovering it after
  a slow CI run) whether to: (a) port literally and accept a slow test,
  (b) reduce the iteration count for the Python test specifically and
  document the deviation, or (c) mark it as a slower/opt-in test. Given
  `CLAUDE.md`'s explicit workload-consciousness for runners, and this
  being the most expensive single test in the whole chapter, (b) with a
  documented deviation is the recommended default absent other
  direction.
* **New core package `src/core/learningutils/`** (`## 4`, `## 9`) is a
  small but genuine first-of-its-kind addition for this chapter (the
  Java package `core.learningutils` -- distinct from the
  already-partially-ported `core.learninggadgets` -- has never been
  touched by a prior chapter's translation). Confirm the naming/location
  choice (`src/core/learningutils/reward_list_utils.py`) is acceptable
  before `core-converter` starts, since it's a new top-level core
  subpackage, not just a new file in an existing one.
* **`Node`/`NodeInfo`/`Family`'s 3-way Java split** (`## 2`) is
  recommended for collapsing into a single `Node` class in Python per
  `CLAUDE.md`'s anti-boilerplate guidance -- flagging explicitly since
  this is a bigger structural simplification than a 1:1 rename, and
  `chapter-converter` should make sure every behavior currently reached
  through `node.info().xxx()` (which is most of the chapter's business
  logic) is preserved as a plain method/property on the single merged
  class, not silently dropped.
* **`StateJumper`'s Java `hashCode`-ignores-`xPos` quirk and
  `StateLane`'s Java `equals`-excludes-`time`/`headingAngleDot` quirk**
  (`## 2`) -- both flagged as safe to NOT replicate (no found production
  behavior depends on the Java partial-equality), but flagging explicitly
  per `CLAUDE.md`'s instruction to report such things rather than
  silently resolve them -- if `chapter-converter` or a reviewer later
  finds a behavior that DOES depend on one of these Java quirks, revisit.
* **`DotFileGenerator`'s exact output format** is not asserted by any
  Java test (`## 7`) -- there is no byte-for-byte ground truth to match,
  giving the Python port real freedom in exactly how the graph is
  represented/exported, as long as the semantic content (labels,
  thick/thin best-path edges, depth cutoff) is preserved per `## 8`. Not
  a risk so much as a note that this is one area where "close enough,
  semantically" is the actual bar, not literal string matching.
* **No documentation/behavior inconsistency found** between
  `docs/chapter-13.md` and the Java source for anything checked in this
  analysis -- unlike chapter 12, this chapter's doc appears fully
  accurate, so there is nothing to flag to the user on that front.
