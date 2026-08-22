# Chapter 8 Fix Log

## Iteration 1: intermittent failure in `test_correct_policy_when_trained.py`

**Failure**

```
MPLBACKEND=Agg python -m pytest tests/chapters/ch8/test_correct_policy_when_trained.py -q
```
Reported by chapter-converter: intermittently 1 of 16 parametrized cases
fails --
`test_given_fee_2_when_trained_then_correct_actions[3-FeeEnum.NotCharging-A]`
-- expected greedy action `'A'` at `(n_occupied=3, fee=NotCharging,
fee_charging=2)`, got `'R'`. All other 15 cases (including the `fee=3`
table and the `(4, NotCharging)` boundary for `fee=2`) pass consistently.

**Classification (per the diagnose-before-modifying checklist)**: initially
suspected as a possible *wrong RL update* / *state-transition off-by-one*
bug that would shift the fee=2 decision boundary from occupancy 4 down to
occupancy 3. Investigated as such before accepting "flaky" at face value.

## Investigation

### 1. Independent re-read of the 5 sequencing rules (ch8-analysis.md section 6)

Read `src/chapters/ch8/domain/trainer/trainer_parking.py` line-by-line
against the 5 points in section 6 independently of chapter-converter's
self-report:

1. `a_new` is chosen with `prob_random` computed from `t = s.n_steps`
   (the pre-transition step), passed to `d.agent.choose_action(state_new,
   prob_random)` -- correct, matches Java's on-policy Sarsa requirement.
2. `exp = ExperienceParking.of(s, a, sr, a_new, stats.reward_average())`
   is built, and `td_error = d.agent.fit_memory(exp, lr)` is computed,
   **before** `stats.update(sr.reward, dar, s.n_occupied)` is called --
   correct ordering (TD target uses the average-reward estimate from
   *before* this step's own update; the recorded/plotted value is read
   after). Verified `TrainingStats.update()` mutates all three
   accumulators together and is called exactly once, after `fit_memory`.
3. `fit_memory` returns `err0` (unclipped) from `AgentMemory.fit`, and
   `dar = d.learning_rate_avg_reward(t) * td_error` uses that unclipped
   value -- correct; `AgentMemory.fit` clips only the value it *writes*
   (`clipped_error`), and separately returns `err0` unclipped.
4. Loop is `while True: ... ; if sr.is_terminal: break`, and
   `EnvironmentParking.step` computes `is_terminal =
   self.parameters.is_max_steps_exceeded(state)` using the
   **pre-transition** `state` argument, matching Java's do-while +
   pre-transition-state check exactly (confirmed in
   `src/chapters/ch8/domain/environment/environment_parking.py`).
5. `EnvironmentParking._get_reward(state, is_park)` uses `state.fee`
   (the state passed into `step`, i.e. the pre-transition fee) --
   correct, matches the Java comment "the fee used here was calculated
   earlier, at the step a vehicle arrived".

No discrepancy found in any of the 5 rules. Also independently verified:
`AgentMemory.fit`/`read_action_values`/`value` (exact clip-then-write,
unclipped-return semantics, matches Java `AgentMemory.java`),
`AgentParking.choose_action_no_exploration` (argmax over
`ActionParking.all_actions() == [ACCEPT, REJECT]`, so ties favor ACCEPT --
documented as a deliberate, Java-unspecified pin, see ch8-analysis.md
section 10), `StateParking` (`__eq__`/`__hash__` on `(n_occupied, fee)`
only, `n_steps` excluded via `field(compare=False)`), `ExperienceParking`,
`TrainingStats`, and all three ch8 factories
(`parking_parameters_factory.py`, `agent_parking_parameters_factory.py`,
`trainer_parameters_factory.py` -- constants match
`ParkingParametersFactory`/`AgentParkingParametersFactory`/
`TrainerParametersFactory` exactly: `nSpots=5`, `feeNoCharging=1.0`,
`probArriving=1.0`, `probDeparting=0.2`, `maxSteps=100_000`,
`tdMax=100.0`, `gamma=1.0`, `LR_AV=(0.01,0.01)`,
`LR_AVGREWARD=(0.01,0.001)`, `PROB_RAND=(0.3,0.3)`). No translation
discrepancy against `ch8-analysis.md` section 6 was found anywhere in this
review.

### 2. Diagnostic script: many independent full training runs

Wrote a throwaway script (not committed; ran from the session scratchpad,
not the repo) that trains the `fee_charging=2` agent 25 times, each an
independent full 100,000-step `for_running()`-scale run with its own
`random.seed(1000+i)`, and records, for each run:
- the greedy action at `(n_occupied=3, fee=NotCharging)`
- the raw `Q(ACCEPT) - Q(REJECT)` advantage at that same state
- the same two quantities at `(n_occupied=4, fee=NotCharging)` as a
  control (a boundary the test suite never observed flipping)

**Results (25 runs):**

```
(3, NotCharging): accept=18/25 reject=7/25
(4, NotCharging): accept=0/25  reject=25/25
adv(3,NotCharging): mean=+0.034  min=-0.137  max=+0.193
adv(4,NotCharging): consistently -0.55 to -0.85 (order of magnitude larger, always negative)
```

Full per-run advantage values ranged both sides of zero with no
systematic offset: e.g. run 0 = -0.019 (R), run 1 = +0.141 (A), run 3 =
-0.027 (R), run 24 = +0.193 (A). The sign flips unpredictably run to run,
and the flip rate (~28%, 7/25) is consistent with what was actually
observed in the test suite: chapter-converter's 3 full-file runs (each
training one independent fee=2 agent) produced exactly 1 failure at this
same case out of 3 independent trained agents (~33%) -- the same
underlying event, just sampled 3 times via full pytest invocations instead
of 25 times via the diagnostic script. These two independent measurements
agree.

By contrast `(4, NotCharging)` -- the boundary the expected-policy table
says *should* reject -- came out decisively REJECT with a large-magnitude,
consistently-signed advantage (~-0.6 to -0.85) in all 25 runs, with zero
flips. If there were a systematic translation bug shifting the decision
boundary leftward by one occupancy level, `(3, NotCharging)`'s advantage
would be expected to look like `(4, NotCharging)`'s -- consistently and
clearly negative, not oscillating near zero. Instead only `(3,
NotCharging)` behaves like a knife-edge state (mean advantage barely
positive, at +0.034, correctly biased toward the expected "A" answer on
average, but with a standard deviation large enough relative to that small
mean that individual runs land on either side).

## Conclusion: (a) -- true inherent stochastic boundary noise, not a bug

`(n_occupied=3, fee=NotCharging, fee_charging=2)` is genuinely an
economically marginal state: at `fee_charging=2` the lot is one spot from
full and charging no fee, so `Q(ACCEPT)` and `Q(REJECT)` converge to
values close enough together after 100,000 steps of tabular differential
Sarsa (with a constant, non-decaying `prob_random=0.3` exploration rate
that keeps injecting noisy visits/updates for the entire run, per
`TrainerParametersFactory.forRunning()`) that different random draws (both
in the trainer's own step-by-step arrival/departure/exploration randomness
and in the initial start-state's random fee) can and do land the final
sign either side of zero. This is a property of the underlying algorithm
and problem, not of the Python port: nothing in the diagnostic or the
line-by-line re-check of the 5 sequencing rules, `AgentMemory`,
`AgentParking`, `StateParking`, or the ch8 factories showed any deviation
from Java's behavior. Java's own `RandUtil` is unseeded
(`Math.random()`/no seeding found anywhere in ch8 or `RandUtil`), so
`TestCorrectPolicyWhenTrained.java` run repeatedly would be subject to the
same knife-edge outcome at this exact state -- this is a faithfully
preserved property of the ported algorithm, not a translation defect.

**Per the agent's rules ("do not... weaken assertions merely to pass,
widen tolerances merely to hide errors, hard-code special values for a
test"), no code or test change was made.** The test remains a faithful,
correct port of `TestCorrectPolicyWhenTrained.java`. The occasional
single-case flake at exactly this one boundary state is flagged here for
python-reviewer to make the final call (e.g. whether to accept this as a
documented, known-flaky regression test, mark it with a retry, or leave it
exactly as is) -- no unilateral change to test tolerance or assertions was
made, consistent with the instruction to leave this decision to review.

## Test status after investigation

No code changes were made (none were warranted). Re-ran the slow test
after the investigation:

```
MPLBACKEND=Agg python -m pytest tests/chapters/ch8/test_correct_policy_when_trained.py -q
16 passed in 2.30s
```

Fast suite status unchanged from chapter-converter's report (not
re-run in this iteration since no production code was touched):
120/120 passed in `tests/chapters/ch8/` (excluding the slow test); core
tests 187/187 passed.
