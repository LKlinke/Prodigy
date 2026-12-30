# The proof-rule layer for loops

The design of the proof-rule layer for loops (#552): what the loop strategies are made of today, which proof
obligations they share, and how they become presets of one layer of candidate sources, proof rules, stopping
policies and presentations. It was decided on 2 December 2026, with three additions (§7 the cross-check of egcalc,
§8 the order and the signature of `park`, §9 the positivity option). It describes `main` at 1407ae1 (with #547);
the rule PRs of §8 implement it and update this page where the code differs.

**Names.** The rules, operators and labels were renamed in v0.7.0 (#572, `design-measure.md` §6.2, §6.3; the
section "As implemented (#572 PR 4)" below). This page uses the new names; the "As implemented" sections of the
rule PRs describe the types of their time (`RuleResult`, `Evidence`, `body_allows`), which `RuleOutcome` replaced.
Old name → new name: `kleene` → `lower_bound_by_iteration`, `lower_induction` →
`lower_bound_by_finite_subinvariant`, `park` → `upper_bound_by_superinvariant`, `park_program` →
`upper_bound_by_second_order_superinvariant`, `exact_fixed_point` → the pair of the upper and the lower rule;
`evt_operator` (Ψ) → `occupation_time_step`, `cav_phi`/`transformer` (Φ) → `second_order_step`, `loop_step` →
`step_where_guard_holds`, `is_evt_fixed_point` → `is_occupation_time_fixed_point` (now
`bounds_of_fixed_point(…).equation`); `VisitingTimes` → `OccupationTimes`, `KleeneState` → `IterationState`. The old
names were removed without aliases (decided for v0.7.0; `design-measure.md` §7).

**Strategy names.** The strategies were renamed in v0.7.0 as well (#572 PR 5, `design-measure.md` §6.5; the section
"As implemented (#572 PR 5)" below). The matrix of §1 uses the new names; the later sections keep the names of their
time. Old name → new name: `invariant` → `check-program-equivalence`, `evt_invariant` → `check-occupation-invariant`,
`evt_synthesis` → `rational-function-enumeration`, `ai_invariant` → `ask-language-model-for-superinvariant` and
`ask-language-model-for-subinvariant`, `unroll` and `mass_threshold` → `iterate` (with `threshold`),
`evt_subinvariant` → `check-finite-occupation-subinvariant`, `evt_sandwich` → `linear-program-search`, `evt_iterate`
→ the exploration mode `explore-occupation-times`. Presets, sources and presentations became one record
`LoopStrategy` with a candidate generator; the source `user` → `UserInput`, `templates` →
`RationalFunctionEnumeration`, `LanguageModel` → `LanguageModelQuery`, `extrapolation` → `RationalFunctionFit`.
An old strategy name is an unknown strategy (no alias table).

It changes the assignment of the second P5b design note (function complexity and record classes, on #512) only
where it says so (§10).

## 1. The strategy matrix

Nine strategies and one exploration mode are registered (`register_loop_strategy`, v0.7.0 names). Each is a
combination of a candidate generator, a proof rule on an operator, a stopping policy and a presentation:

| strategy | generator | rule (operator) | stopping | presentation | guarantee |
|---|---|---|---|---|---|
| `iterate` | – | `lower_bound_by_iteration` (Ψ in exit-part form) | N iterations, or captured mass ≥ threshold (with a cap unless `iterations=unlimited`); no mass inside; fixed point (#508) | iterates in the trace, progress in % with a threshold | lower; exact on zero inside mass or a fixed point |
| `explore-occupation-times` (exploration mode) | `RationalFunctionFit` (shown only) | `lower_bound_by_iteration` on Ψ | N iterations | iterates, exploration table | lower; unknown if the body was over-approximated |
| `check-program-equivalence` | `UserProgram` (a loop-free program) | `upper_bound_by_second_order_superinvariant` on Φ (`second_order_step` + `second_order`) | – | constraints, refutation witness | upper; unknown for an under-approximated body |
| `check-occupation-invariant` | `UserInput` (a GF) | the pair `upper_bound_by_superinvariant` + `lower_bound_by_finite_subinvariant` on a fixed point of Ψ | – | certificate | exact / upper / unknown; a refuted sign refutes the candidate (§4) |
| `rational-function-enumeration` | `RationalFunctionEnumeration` (`exact/`) | as `check-occupation-invariant` | time limit, degree | certificate | as `check-occupation-invariant` |
| `ask-language-model-for-superinvariant` | `LanguageModelQuery` | as `check-occupation-invariant`, on each candidate | number of candidates | per-candidate messages | as the rule |
| `ask-language-model-for-subinvariant` | `LanguageModelQuery` | `lower_bound_by_finite_subinvariant`, on each candidate | number of candidates | per-candidate messages | as the rule |
| `check-finite-occupation-subinvariant` | `UserInput` (a GF) | `lower_bound_by_finite_subinvariant` on Ψ | – | certificate with mass and gap | lower; exact if the gap is 0 |
| `linear-program-search` | LP (`bounds/`) | `lower_bound_by_finite_subinvariant` + `upper_bound_by_superinvariant` on Ψ, **checked by egcalc** | LP size (`size`), template shapes (`lower`, `upper`; `upper=none` searches none), `objective`, `per-query`; rounds | certificate, query intervals | lower, with a per-state upper bound if the superinvariant has finite mass; query bounds |
| `auto` | – | sequence: `rational-function-enumeration` (accepted only if exact), else `iterate` | – | "Automatic: …" | as the chosen one; keeps the upper query bounds of an inexact enumeration |

Before v0.7.0 the table had ten rows: `iterate` was `unroll` and `mass_threshold`, the two language-model
strategies were one, `ai_invariant`, with a parameter `form`. The notes below are from that time.

**What does not fit cleanly.**
- `unroll`/`mass_threshold` iterate the body on the inside part and accumulate the exit part. That is `lower_bound_by_iteration` on
  Ψ written in "exit part" form: `non_sat_N = ⟨Ψ^N(0)⟩_¬G`. The fixed-point stop (#508) is a separate exactness
  argument; it is not part of the iteration. It is **one rule with three stopping policies**, plus the fixed-point check
  as an optional exactness test.
- `ai_invariant` is not a rule. It is a source followed by one of two presets, and its own loop keeps the best
  candidate. So it is a preset over presets.
- `auto` is a sequence of presets with an acceptance condition ("exact only"). It stays a preset sequence.
- `invariant` (the second-order rule on Φ with a program as candidate) and the EVT rules on Ψ have different candidate languages.
  They share the theorem, not the operator (§3).
- `evt_iterate`'s extrapolation only shows a guess; no rule consumes it. In the layer it becomes a source that
  feeds `evt_invariant`/`evt_subinvariant` on request.

## 2. The obligations

Four obligations, all three-valued (`True` = proven, `False` = refuted with a witness, `None` = undecided) and with
a reason ("how"). Today's deciders:

### `nonneg(f)`: all coefficients of the power series of f are ≥ 0
| decider | where | chain |
|---|---|---|
| `decide_nonneg` | `loops/invariants/bounds/subinvariant.py:43` | product form exact (`ProductFormSeries.first_negative`) → `nonneg_by_construction` → `PositivityHeuristics.MIXED_RAT_FUNC` |
| `_positivity` | `loops/invariants/exact/strategies.py:110` | `nonneg_by_construction` → exp/log polynomial (`_exp_polynomial_positivity`) → independent factors (recursive) → the configured `SynthesisStrategy.positivity_heuristics` |
| `first_negative` | `distribution/gf/rules/product_form.py` (`ProductFormSeries`; `GFCalculus` subclasses it) | product form only |
| `invariant_synthesis` | `loops/invariants/exact/invariant_synthesis.py:201` | the configured heuristic only (filters candidates; `_positivity` re-checks the chosen one) |

The rule classes live in `distribution/gf/rules/coefficient_signs.py` (`nonneg_by_construction`),
`distribution/gf/rules/product_form.py`, and in `analysis`: `loops/invariants/exact/exp_polynomial.py`,
`log_polynomial.py` and `heuristics/positivity/*`.

**Unified chain** (cheap and complete classes first; each returns a verdict only with a proof):
1. **Polynomial** (finite support): read the coefficients. Class: polynomials.
2. **Product form exact**: `P / ∏(1 − r_i X_i^{p_i})` with rational `r_i ≥ 0`: the finite positivity check of
   `ProductFormSeries`. Decides both ways with a witness. Class: eventually geometric series.
3. **By construction**: sums, products and `1/(c − R)` of non-negative parts (`nonneg_by_construction`). Proves
   only `True`.
4. **Exp/log polynomial**: `A·exp(c·k) + B`, `P + Q·log(1 − c·k)` (#323). Decides both ways.
5. **Independent factors**: a product over disjoint variables is decided per factor (recursion into 1–4, 6).
6. **Rational-function rules** (today's "heuristics"): `RationalFunctionDenomSign`, `SingleRationalFunction`,
   `SumPositivity`, `FinitePolynomialPositivity`, dominant root rejection. They are sound (`logical.py`, and the
   docstrings), so the order only changes the cost, never the verdict.

`IterateTermsHeuristic` inspects the first ten coefficients. It answers `False` on a negative one (a witness) and
`True` only for a finite series whose coefficients it has all seen, so it is sound both ways. In the chain it
belongs next to step 1 as the witness search for `False`.

### `finite_mass(f)`: `|f| = f(1, …, 1) < ∞` for f with non-negative coefficients, and its value
| decider | where | method |
|---|---|---|
| `finite_mass` | `exact/strategies.py:53` | independent factors → entire exp polynomial → log form → Pringsheim on `f(t, …, t)` |
| `exact_mass` + `rational_mass` | `bounds/subinvariant.py:73`, `distribution/gf/rules/product_form.py` | product form; else rational with Pringsheim |
| `ProductFormSeries.mass` | `distribution/gf/rules/product_form.py` | product form (∞ if some `r_i ≥ 1` with a non-zero tail) |
| `unrolling._finite_mass` | `loops/unrolling.py:26` | the engine's mass, `None` on `NonFiniteMarginalError` or a non-number (used by the fixed-point test) |

**Unified chain**: product form → independent factors → exp/log → Pringsheim (rational) → the engine's mass for a
finite support. The value at 1 is returned only together with `True`. `unrolling._finite_mass` is not a decider
of the same obligation: it reads the mass of a distribution that is a measure already. It stays a
`Distribution` operation ("proven finite mass of a measure").

### `leq(a, b)`: `a ≤ b` coefficient-wise
Today it is always written as `nonneg(b − a)` (`subinvariant`: `Ψ(ν) − ν`; `verify_certificate`: in egcalc). It
stays a thin wrapper, so that the reason names both sides.

### `equal(a, b)`
`Distribution.decide_equal` (`distribution/distribution.py`, `gf/base.py`, the SymPy engine) with the rules in
`distribution/gf/rules/equality.py`. It is used by `is_evt_fixed_point` and the fixed-point stop of `kleene`. No
change, only the three-valued type with a reason.

### Place and engine hooks
- **Place:** `prodigy/distribution/gf/rules/obligations.py` (the chains). The rule classes go to
  `distribution/gf/rules/positivity/` (from `heuristics/positivity/`), `exp_polynomial.py` and
  `log_polynomial.py` (from `loops/invariants/exact/`), and the convergence criteria of `series_identity.py`
  (`converges_on_unit_polydisc`). The latter is a statement about a GF, not about a loop; `formal_loop` stays in
  `analysis`, because it reads the loop body. `distribution` imports nothing from `analysis`
  (`tests/test_layering.py`).
- **Entry point:** `Distribution.decide_nonneg()` and `Distribution.decide_finite_mass()`, shared logic in
  `gf/base.py`. The rules work on SymPy expressions as today. **Engine hooks** are needed only where an engine can
  do a step faster or more exactly:
  - `to_sympy` (exists);
  - `rational_parts` (numerator and denominator as polynomials; GiNaC `numer_denom`);
  - `count_real_roots(poly, 0, 1)` (Pringsheim);
  - `product_form` (the denominator factorisation).

  The first version uses SymPy for all of them on both engines, as today. The hooks are added only where the
  measurement shows a cost.
- **Return type:** `Verdict(value: Optional[bool], reason: str, witness: Optional[...])`, frozen, in
  `distribution`. It is the three-valued type the verdict PR (B) introduces for `equivalence`. Both use the same
  type.

### As implemented (rule PR 1)
- The chains are `decide_nonneg`, `decide_finite_mass` and `leq` in `distribution/gf/rules/obligations.py`, in the
  order above; `Distribution.decide_nonneg(rule)` and `Distribution.decide_finite_mass()` call them
  (`gf/base.py`). The witness of a refuted `nonneg` is a `NegativeCoefficient` (state and coefficient, or only the
  argument of a rule that refutes without one, e.g. the dominant root rule); `decide_finite_mass` returns a
  `MassVerdict(verdict, value)` whose refutation names why the series diverges at 1. These types and the
  `PositivityRule` protocol are in `distribution/values.py`, so that the interface imports no rule.
- **Deviation:** the product form comes before the polynomial step. It decides every polynomial without parameters,
  with the same witness and message as `subinvariant` gave before (the first negative coefficient in the order of
  the variables); the polynomial step then adds the polynomials with parameters.
- Step 6 tries `RationalFunctionDenomSign` and then the configured rule, if it is another one. `subinvariant`
  passes no configured rule (as before, it used `MIXED_RAT_FUNC` only); `exact/strategies._positivity` passes the
  rule of the synthesis strategy, now also for a candidate given as text.
- **Deviation:** `IterateTermsHeuristic` is not part of the chain (only as the configured rule). It needs an engine
  to expand the series, and in the three deciders a refutation and an undecided verdict give the same guarantee
  (only the message differs). The decider of `<=` on distributions searched the first coefficients for a witness
  the same way; rule PR 2 made it a step of the chain (below).
- `finite_mass` of `exact/strategies` now starts with the product form, and the mass of ν in `subinvariant` uses the
  whole chain (before: product form, then Pringsheim).
- The convergence criterion (A) is `distribution/gf/rules/unit_polydisc.py`; `analysis.values.sym` delegates to
  `distribution.engine_text.parse_value`.
- **Since PR 10 of #572** the rules call the interface on the objects: `is_non_negative`, `is_less_or_equal`,
  `has_finite_mass() → Verdict[str]` (`MassVerdict` removed; the value is `mass()` once proven),
  `converges_on_unit_polydisc()` and `has_mass_at_most(other)`. The chains take distribution objects
  (`ClosedForm` removed), and the rules do no arithmetic on masses: residuals are masses of measures
  (`rules/common.missing_mass`). `analysis.values.sym` is gone (a test helper, `tests/values_as_sympy.py`);
  `design-measure.md` §7 (PR 10) lists the rest.
- **Since PR 11c of #572** a rule takes measures and asks only them: Ψ runs on the measure, and the order and the gap of
  the lower rule come from one question, `image.remainder(nu)`. The strategy converts its candidate before it applies a
  rule (`candidate_measure`, formerly `non_negative` of the rules). `design-measure.md` §7 (PR 11c) lists the rest.
- **Since the PR on decision 14 of #572** a rule runs the body itself, on a proven measure, and one run gives the image,
  the violation mass and the guarantee of the body (`OccupationStep`). A formula goes through a body only in
  `step_of_candidate`, to solve for parameters or to refute a candidate that is not proven to be a measure; its result
  never proves (`design-measure.md` §4.10). #635 tracks whether this exception shows a missing concept.

## 3. The operators

| operator | today | built at |
|---|---|---|
| Ψ_g(H) = g + ⟦B⟧(⟨H⟩_G) (EVT) | `evt_operator` | `exact/invariant_verification.py:31` (used by `is_evt_fixed_point`, `evt_invariant_check`, the synthesis) |
| | inline | `bounds/subinvariant.py:99` (`analyzer(loop.body, …, invariant.filter(loop.cond), zero)` + `distribution`) |
| | inline | `loops/exploration.py:247` (`evt = distribution + analyzer(body, …, evt.filter(cond), error_prob)`) |
| | own semantics | `bounds/synthesis.py:356` (`padd(init, calc.run(body, calc.restrict(numerator, guard)))`) and `sandwich.py` (`_post`, the LP rows in `TemplateLP`) |
| | exit-part form | `loops/unrolling.py:78`, `:137` (Kleene with the exit part accumulated) |
| Φ (Park on the output transformer) | `cav_phi` (`language/operations.py`) + `second_order.check_equivalence` | `loops/invariants/park.py:47`; Compare (`equivalence/verdict.py:134`) uses `check_equivalence` without `cav_phi` |

**One place:** `loops/rules/operators.py`.
- `evt_operator(frame, loop, g, H) -> Distribution` (moved, unchanged; since #572 `occupation_time_step`, on measures,
  which returns the image Ψ_g(H), the violation mass V(H) and the guarantee of the body from one run).
- `exit_part(H, guard)`, already in `loops/common.py`.
- `transformer(frame, loop, invariant_program)`: `cav_phi` plus the call into `second_order` (since #572
  `second_order_step(loop_program(...), I)`; `transformer` was removed in v0.7.0). `second_order`
  stays where Compare finds it.

`exploration.py` passes `error_prob` instead of zero into the body. This is a difference: Ψ is defined on the
violation-free part, and `_require_unconditioned` guarantees `error_prob = 0` there. With the shared operator it
passes zero, which gives the same result under that precondition.

The egcalc semantics stays as the **LP's** operator (the LP rows need it), but it no longer decides (§5).

## 4. The four rules

Every rule takes a candidate and its context and returns `RuleResult(guarantee: Guarantee, evidence: Evidence)`.
`Guarantee` comes from #553, and `Evidence` lists the obligations with their verdicts and reasons. A rule never
raises for "not proven"; it returns `Guarantee(UNKNOWN)` with the failed obligation. It raises only for "not
applicable" (`UnsupportedLoopError`: observe, fragment).

| rule | signature | theorem | side conditions | guarantee |
|---|---|---|---|---|
| `lower_bound_by_iteration` | `iterate_to_lower_bound(frame, loop, state, stop, hooks)`, `lower_bound_by_iteration(remaining, *, fixpoint, scope_kind) -> RuleOutcome` | ⟨Ψ^N(0)⟩_¬G ⪯ ⟦while⟧(g) for every N; the inside mass bounds what is missing | none (also with `observe`: the violation mass is carried) | lower with residual = inside mass; exact if the inside part is provably 0 or a fixed point (#508) |
| `upper_bound_by_superinvariant` | `upper_bound_by_superinvariant(frame, loop, g, I) -> RuleOutcome` | Ψ(I) ⪯ I, I ⪰ 0 ⟹ ⟦while⟧(g) ⪯ ⟨I⟩_¬G | `non_negative(I)`, `less_or_equal(occupation_time_step(I), I)`, the **series identity** (#276), for a formal loop body the convergence of the exit part (#393), for a body with `observe` a violation mass V(I) below 1, `body` | upper, for the output and the violation mass V(I) |
| `lower_bound_by_finite_subinvariant` | `lower_bound_by_finite_subinvariant(frame, loop, g, ν) -> RuleOutcome` | ν ⪯ Ψ(ν), ν ⪰ 0, \|ν\| < ∞ ⟹ ⟨ν⟩_¬G ⪯ ⟦while⟧(g), missing mass ≤ \|Ψ(ν)\| − \|ν\| | `non_negative(nu)`, `less_or_equal(nu, occupation_time_step(nu))`, `finite_mass(nu)`, `body` | lower, residual = gap (never more than \|g\| − \|⟨ν⟩_¬G\|, which is used only if the gap is not known or the body was under-approximated); exact if the gap is 0 |
| the pair on a fixed point (formerly `exact_fixed_point`) | `bounds_of_fixed_point(frame, loop, g, I) -> FixedPointBounds` | converts I to a measure and runs the body on it once; both rules on I = Ψ(I); equal bounds are exact | `equal(I, occupation_time_step(I))`, `non_negative(I)`, `finite_mass(I)` (else only the upper rule) | exact; upper if the mass is infinite or undecided |

**A refuted sign refutes the candidate (decided in #572).** The occupation times of a loop that starts on a measure
are non-negative, so a fixed point with a proven negative coefficient is no occupation invariant, although its
equation holds: the homogeneous equation `I = ⟦body⟧(⟨I⟩_G)` can have solutions of any sign, e.g. for a symmetric
random walk.
- `check-occupation-invariant` ends with the verdict `refuted` and the negative coefficient with its state as the
  witness (`coefficient`, `at`), like a wrong fixed-point equation. Every solution for the parameters of the candidate is a fixed
  point of its own: one with a refuted sign is passed over for the next one. If none is left, the verdict is
  `unknown`, because the search for solutions is incomplete.
- `rational-function-enumeration` discards the solution and goes on with the search. It decides the sign with the
  configured positivity rule and then, if that decides nothing, with the premise `non_negative(I)` itself.
- An undecided sign gives no guarantee, as before.
- The start of an inner loop is no measure if it comes from the formula of a candidate of the outer loop that is not
  proven non-negative. There the check does not refute, and the result has no guarantee. An outer candidate that is proven
  to be a measure runs through the body as one, so an inner invariant with a negative coefficient is refuted.

**At one place, in `rules/common.py`:**
- **The approximated body (`scope.kind`).** The operator runs in a `sub_analysis`, and its scope kind is a parameter
  of every rule (since the PR on decision 14 of #572 it comes with the step, `OccupationStep.body`):
  - over-approximated body (Ψ' ⪰ Ψ): sound for `park`, unsound for `lower_induction` and `kleene`;
  - under-approximated body (Ψ' ⪯ Ψ): sound for `lower_induction` and `kleene`, unsound for `park`.

  Today this is in `park._strategy_invariant`, `exact/strategies._evt_outcome_kind` and `exploration`.
  `evt_subinvariant` needs none: its fragment (`LOOP_FREE_BODY`) forbids nested loops. The table becomes one
  function `body_allows(rule, scope_kind) -> bool`.
- **The series identity (#276, #393).** It applies to `park` and `exact_fixed_point` with a candidate whose series
  may diverge. Finite mass, convergence on the unit polydisc or a formal loop body is a reason. With a formal loop
  body, the exit part must converge at 1 (#393). This moves unchanged from `exact/strategies` into the `park` rule.
  For the LP's super-invariants it holds when all rates satisfy `r_i ≤ 1` (the product form then converges on the
  open polydisc). The planner may choose larger rates, so the `park` rule checks it like for any other
  candidate. It must not be assumed when the LP becomes a source (§5).
- **`observe`.** There are two different conditions today:
  - *before* the loop (`_require_unconditioned`, `requires_unconditioned` for the GUI): Ψ assumes
    `error_prob = 0`;
  - *in the body* (only `subinvariant.py:94`): lower induction does not separate conditioning from
    non-termination.

  The EVT rules declare both. `kleene` needs neither.

### The body: `observe` and calls (corrected in v0.7.0)
A body may call a function, and what matters for a rule can be inside it. Two assumptions of the sections above were
wrong: that only the lower rule is concerned with an `observe` in the body, and that a body without a loop of its own is
analysed exactly.

- **`observe` in the body or in a function it calls** (`observe_in_body`). The loop adds violation mass, and its
  output is conditioned on it. With the violation step V(H), the mass that ⟦body⟧(⟨H⟩_G) loses to an `observe`, the
  violation mass of the loop is V(lfp Ψ). `upper_bound_by_superinvariant` returns V(I) ⪰ V(lfp Ψ) next to ⟨I⟩_¬G;
  if V(I) is proven below 1, the conditioned output is bounded by ⟨I⟩_¬G/(1 − |V(I)|), otherwise there is no guarantee. For a
  fixed point with finite mass and an exactly analysed body, V(I) = V(lfp Ψ), and the pair stays exact. The proof is in
  `SharedPremises.violation_premise`. `lower_bound_by_finite_subinvariant` refuses such a body.
- **`observe` after the loop.** The state after an upper bound is a pair (U, ε_U) with μ ⪯ U and ε ≤ ε_U, and every
  statement keeps this, but conditioning divides by 1 − ε_U. Since 1/(1 − t) increases on [0, 1), the quotient is an upper
  bound of μ/(1 − ε) if ε_U < 1, and it says nothing if ε_U ≥ 1. The condition is checked where the state is divided
  (`prodigy/analysis/conditioning.py`, with the proof), not in the rules, so it covers several loops and several
  `observe`. Proven is either ε_U < 1 for a number, or \|U\| + ε_U ≤ 1, which also covers parameters. Otherwise the
  result has no guarantee. A lower bound needs no condition, because ε_N ≤ ε < 1. A block `query { x = …; observe(…) }`
  conditions the values of x given the other variables. Its assignment must not read x (not implemented), so the block is
  linear and a body may contain it. On an upper or a lower bound the assignment must not call a function with a loop
  either, otherwise the shares of the values are ratios of a bound (`queryblock_handler.handle`).
- **A call of a function with a loop** (`lower_bound_by_finite_subinvariant`). The step runs in a sub-analysis, like
  that of the upper rule. If its loops were under-approximated, ⟨ν⟩_¬G is still a lower bound, but the gap
  \|Ψ'(ν)\| − \|ν\| leaves out what the body misses, so the residual is \|g\| − \|⟨ν⟩_¬G\|; if they were
  over-approximated, there is no guarantee.
- **Refutations.** I ≠ Ψ'(I) or ν ⋠ Ψ'(ν) for an approximated step Ψ' refutes the candidate only if it carries over to Ψ:
  never for the equation, and for ν ⋠ Ψ'(ν) only if Ψ' ⪰ Ψ. Otherwise the verdict is `unknown`.

### As implemented (#572 PR 4: names, outcome and body premise)
- **Names.** The rules live in `rules/lower_bound_by_iteration.py`, `rules/lower_bound_by_finite_subinvariant.py`
  and `rules/upper_bound_by_superinvariant.py` (with the second-order variant); the operators in
  `rules/operators.py`; the constants `LOWER_BOUND_BY_ITERATION`, … and the premise labels (`non_negative(I)`,
  `finite_mass(I)`, `equal(I, occupation_time_step(I))`, `less_or_equal(occupation_time_step(I), I)`, `series
  identity`, `body`) in `rules/common.py`. PR 4 kept the old modules and names as deprecated aliases; PR 5 removed
  them (decided: no deprecation period; `tests/analysis/test_removed_names.py`).
- **`RuleOutcome(guarantee, verdicts, values)`** replaces `RuleResult`/`Evidence`/`Obligation`. `verdicts` is an
  ordered dict of premise label → `Verdict` (`Proven`, `Refuted` with its witness, `Undecided`); `values` holds the
  data of the certificate (the exit part, the masses, the gap, a witness). `RuleOutcome.if_proven(verdicts,
  offered, values)` gives the offered guarantee if every premise is proven, else `UNKNOWN`; `failed` and `reason`
  name the first premise that is not.
- **The body premise** is the verdict `body` of each rule (`body_premise`), justified in the rule's docstring:
  the iteration is sound for an exact or under-approximated body (Ψ' ⪯ Ψ gives Ψ'^N(0) ⪯ lfp Ψ), the upper rules
  for an exact or over-approximated one, the finite subinvariant only for an exact one: an under-approximated body
  keeps ν ⪯ Ψ(ν), but underestimates the missing mass |Ψ(ν)| − |ν| (`design-measure.md` Appendix A, 10). The
  table `_SOUND_BODIES` and `body_allows` are gone.
- **`is_occupation_time_fixed_point`** decided `equal(I, occupation_time_step(I))` for the check of a given
  candidate and for the synthesis. Now `bounds_of_fixed_point` decides it, on the measure if I is proven to be one, else on
  the formula (which may refute I, but proves nothing).
- **The exact fixed point is dissolved** into the pair (`invariants/exact/fixed_point.py`): the premises the two
  rules share are decided once (`SharedPremises`), `combine` gives the guarantee and the message of the former
  rule in every row of its table (`tests/analysis/test_fixed_point_pair.py`). The check of #393 moved into
  `upper_bound_by_superinvariant` (Appendix A, 11). The module `rules/exact_fixed_point` is gone.

### As implemented (#572 PR 5: strategy names and roles)
The strategies have the names, groups and texts of `design-measure.md` §6.5, and the roles of §6.4 are flat:

- **One record.** `LoopStrategy` (`loops/api.py`) holds the parts that `Preset`, `Presentation` and `Source` held:
  `generator`, `rule`, `stop`, `during` and `outcome`, next to the texts (`StrategyTexts`, kept: the five texts a
  user reads), the parameters, the `group` and the `menu` entries. `run` refuses a violation mass first
  (`requires_unconditioned`), then builds the stopping policy, what is shown, the generator, the rule's result and
  the `LoopOutcome`. The old form `LoopStrategy(run=...)` and `presets.py` were removed without a deprecation path.
- **Generators are iterables.** A generator class is built per loop from the task and the stopping policy
  (`UserInput(task, stop, param=…, kind=…)`, `RationalFunctionEnumeration(task, stop)`,
  `LanguageModelQuery(task, attempts)`) and yields `Candidate`s from `__iter__`, so a second pass asks again instead
  of being silently empty. `CandidateGenerator` is the protocol "iterable over `Candidate`". `RationalFunctionFit`
  (`exploration.py`) is built from the iterates of the exploration; no rule consumes it. A generator opens no
  sub-analysis: the rule iterates it inside one, so that the CLI's output stays the same.
- **Candidates.** `Candidate(kind, value, text, generator, nonnegative, bounds, certificate)`; `value` is
  parsed by the generator (a generating function or, from `UserProgram`, a program; since #572 PR 11b), `text` is the
  candidate as proposed; the kind is
  the enum `CandidateKind` (`SUPERINVARIANT`, `FINITE_SUBINVARIANT`, `SECOND_ORDER_SUPERINVARIANT`), `generator` the
  class name of the generator. `bounds` is what the rules say about a fixed point, if the generator applied them to
  find the fixed points among its proposals (the enumeration, `UserInput` after solving the parameters), so that the
  body does not run again.
- **The leftovers of PR 4.** `evt_invariant_check` became `UserInput.__iter__` (the parameter solving is
  `_fixed_points`), `synthesize_evt_invariants` became `RationalFunctionEnumeration.__iter__`,
  `evt_subinvariant_verification` → `check-finite-occupation-subinvariant` (the name of its strategy and CLI command),
  `_evt_certificate` → `_occupation_invariant_certificate`; the module paths `loops.unrolling` →
  `loops.iteration` and `loops.invariants.park` → `loops.invariants.program_equivalence`.
- **No aliases** (decided: v0.7.0 ships without a deprecation period). The old strategy names, the old names in
  `prodigy.analysis.tools`, the old module paths and the old CLI commands fail: `get_loop_strategy` and
  `validate_decisions` give "Unknown loop strategy … Known strategies: …" (`--loop`, `--decisions`, the catalog, the
  GUI's requests). A GUI setup saved with an unknown strategy restores, and the loop's card uses the default
  strategy and says so (`mode-setup.js: unknownStrategy`). The release notes have the table old → new.
- **`iterate`.** One strategy with `iterations` (an int or `unlimited`) and an optional `threshold`; the menu has
  an entry for each (N iterations, and until a threshold with `iterations=unlimited`). The certificate type is `iterate`
  for both; the threshold variant has `threshold` and `captured_mass`.
- **Groups.** `upper_bound`, `lower_bound`, `two_sided_bound`, `exact` (empty for now) and `other`; `auto` has no
  group, and the exploration mode `explore-occupation-times` (group `exploration`) is listed apart in
  `prodigy strategies`, the interactive menu and the GUI. The interactive menu numbers its entries in this
  order (`auto` 1, the exploration last) instead of the keys of v0.6.
- **Certificates and details.** The `type` of a certificate is the name of its strategy
  (`check-occupation-invariant`, `rational-function-enumeration`, `iterate`, `explore-occupation-times` with the
  key `occupation_times` instead of `evt`, …); `ai_attempts` and `automatic` keep theirs.
- **CLI.** The commands `evt_lower_bound` and `evt_sandwich` are `check-finite-occupation-subinvariant` and
  `linear-program-search`; the old names are unknown commands. The language-model
  prompts say "occupation times".

### As implemented (rule PR 2, first part)
Rule PR 2 lands in three PRs, one after the other: the operators and the four rules (this part), then `ordering`'s
decider in the `nonneg` chain, then the strategies as presets with the `Reporter`. This part changes no result,
message, certificate or log.

- **Operators** (`loops/rules/operators.py`): `evt_operator` (moved from `exact/invariant_verification`),
  `exit_part`, `loop_step` (one step of the Kleene iteration in exit-part form) and `transformer` (Φ, building the
  program for `cav_phi`). Every Ψ site of §3 calls them, except the LP's own copy in `bounds/` (rule PR 3).
  `evt_iterate`, a sixth variant of Ψ before (§11), now calls `evt_operator` too; it passes the violation mass of
  its entry, which `require_unconditioned` proves zero, so that GiNaC prints its iterates as before.
- **Rules** (`loops/rules/`): `kleene`, `park`/`park_program`, `lower_induction` and `exact_fixed_point` return
  `RuleResult(guarantee, evidence)`; `Evidence` lists the obligations (`Obligation(name, verdict, reason)`), the
  messages that explain the guarantee, and `data`, the values for the certificate (the lower bound of
  `lower_induction`, the masses, a witness). `rules/common.py` has `body_allows(rule, scope_kind)`, the two
  conditions on `observe` (`require_unconditioned`, `require_no_observe_in_body`), the obligations as the loop rules
  call them (`nonneg` with the positivity rule of the synthesis strategy, `finite_mass`) and the series identity
  (`series_identity`, `exit_part_converges`).
- **Decided: the signature of `park`.** Two entry points over one core: `park(frame, loop, g, I, config=None)` on
  Ψ with a generating function (`nonneg(I)`, `leq(Ψ(I), I)`, the series identity) and
  `park_program(frame, loop, I)` on Φ with a loop-free program (the equivalence of Φ(I) and I, refuted only with a
  witness, which the rule searches). `upper_bound(scope_kind, evidence)` is the shared core. The variants share the
  theorem and the guarantee but none of their checks; one entry point would branch on the candidate's type at once
  and return evidence of two shapes behind one signature.
- `unroll`, `mass_threshold` and `evt_iterate` share one Kleene implementation: the loop `iterate(frame, loop,
  state, stop, hooks)` and the guarantee `kleene_guarantee`. The state has two representations of the same iterates:
  `Iteration` (**I**, exit-part form, with the fixed-point stop of #508) for `unroll` and `mass_threshold`, and
  `VisitingTimes` (Ψ^N(0) itself) for `evt_iterate`, which shows the iterates. The stopping policy is a function of
  the state (N steps, a captured mass, a cap), the presentation a pair of hooks around each step.
- **Deviation:** a `RuleResult` carries no output distribution; the strategies take it from the evidence
  (`lower_induction`, `park`) or from the iteration (`kleene`).
- **Deviation:** `exact_fixed_point` takes the obligation `equal(I, Ψ(I))` from its caller instead of deciding it
  again: the check of a given candidate (`evt_invariant_check`) and the synthesis (`is_evt_fixed_point`) both need
  Ψ(I) to solve for parameters and accept only a proven equation.
- **Deviation:** `lower_induction` raises `VerificationError` (as before), not `UnsupportedLoopError`, for an
  `observe` in the body, so that messages stay the same. `evt_subinvariant_verification(frame, loop, state, nu)`
  (strategy and CLI `evt_lower_bound`) reports the rule and raises for the first obligation that is not proven, with
  the same messages and details as before; it returns the `RuleResult`.
- `park` on Ψ has no strategy yet; rule PR 3 uses it for the sandwich's super-invariant. In this part its `leq` read
  the engine's difference I − Ψ(I): `leq` without a difference subtracted the closed forms in SymPy, and the chain
  did not decide that sum of two rational functions. The second part removes the need (below).

### As implemented (rule PR 2, second part)
The decider of `<=` on distributions (`gf/rules/ordering.py`, removed) is now part of the chains.

- `decide_nonneg` gains three steps after the six of §2, each tried only when the steps before are undecided, so
  that every verdict and message the chain gave before stays as it was:
  1. **finite measure** (`check_series`, step 7 of the chain): proves `nonneg`, never refutes;
  2. **lowest terms**: the chain again on the closed form cancelled to lowest terms, its reason prefixed with
     "in lowest terms: ". The sum of two rational functions is not in lowest terms, and the rules on rational
     functions read numerator and denominator as they are; cancelling first would lose proofs by construction,
     which read the form as it is written;
  3. **the engine's coefficients**, for a closed form of a distribution: a finite distribution is decided
     completely (proven, or refuted by its first negative coefficient), and the first `SEARCH_COEFFICIENTS` (20)
     coefficients of an infinite one are searched for a witness. This was the decider of `<=`.
- `leq(f, g)` on distributions first decides `f == g` ("they are equal"), then `nonneg` of the engine's difference
  `g − f`, then the old fallback of `<=` (a finite `f` below a `g` whose coefficients are proven non-negative,
  `dominates_finite`). `Distribution.decide_le_verdict` calls `leq`; `OrderVerdict` is gone, the verdict is a
  `Verdict` whose witness is a `NegativeCoefficient` (`holds` is `value`). `prodigy.distribution.ordering` re-exports
  what is left (`Coefficient`, `SEARCH_COEFFICIENTS`, `dominates_finite`, `UndecidedComparisonError`).
- `leq` no longer takes the difference. With the lowest-terms step it decides the difference of two closed forms
  that cancels (the class `c·(1+qx)(1+q²x²)/(1−q⁴x⁴)` against `(c+d)/(1−qx)` plus a common summand, which SymPy's
  subtraction left undecided); `park` passes I and Ψ(I) as distributions, so the engine subtracts them.
- **Deviation: the normalisation is not an engine hook.** The brief asked for `together`/`cancel` as an engine hook.
  The GiNaC bindings have no `normal()` on their distributions, and the rules of the chain read SymPy expressions on
  both engines (`ClosedForm.value`); the normalisation is therefore the shared `_cancel` of
  `gf/rules/value_at_one.py`, which both engines already use, and the engine's part is the subtraction of two
  distributions (the closed form of the difference comes from the engine). No branch on the engine.
- The tests of the chain's rules moved from `tests/analysis` to `tests/distribution`: `test_positivity_rules.py`
  (from `test_positivity_heuristics.py`; its four tests of the synthesis strategies are in
  `tests/analysis/test_synthesis_positivity_rule.py`), `test_exp_log_polynomial.py` (from
  `test_counter_operators.py`) and `test_unit_polydisc.py` (from `test_evt_series_identity.py`).
- `mass_threshold` has the guard of `unroll` for a mass that is not finite (§11), for the residual and for the
  captured mass in its stopping condition (a captured mass that is not finite reaches every threshold).

### As implemented (rule PR 2, third part)
The strategies are presets (`loops/presets.py`), and the parts of the analysis report instead of printing.

- `Preset(source, rule, stop, present)` with `present = Presentation(outcome, during)`. `Preset.run` builds the
  stopping policy from the parameters, then what is shown while the rule runs (`during`, e.g. the `Hooks` of an
  iteration), then the candidates, then the rule's result, which `outcome` turns into the `LoopOutcome`. Only the
  rule decides the guarantee. Eight strategies register `Preset.run` under their old names; `auto` stays a sequence
  of presets with the acceptance condition "exact", and `evt_sandwich` becomes a preset with rule PR 3. The CLI,
  `prodigy analyze --loop` and the GUI list the same strategies as before.
- Sources: `user(param, kind)` (`invariant` with a program, `evt_invariant` and `evt_subinvariant` with a GF),
  `templates` (`exact/strategies`; certified candidates first), `LanguageModel` (`ai.py`) and `extrapolation`
  (`exploration.py`). `Candidate(kind, value, origin, nonnegative, scope_kind)`.
- `ai_invariant` is a preset over presets: the source is the language model, the rule runs the preset of the form
  (`evt_invariant` or `evt_subinvariant`) on each candidate, the stopping policy is the number of attempts (the
  first proven candidate is final unless it is a sub-invariant that misses mass). The rule tells the source why a
  candidate was rejected (`LanguageModel.rejected`) and which sub-invariant is the best so far (`best`); the model
  hears both in its next request, as before.
- **Deviation: a source gets the stopping policy** (`Source = Callable[[LoopTask, Any], Iterator[Candidate]]`, not
  `Callable[[LoopTask], …]` as in §5). The language model needs both parameters of `ai_invariant`; reading a
  parameter twice would ask the user twice in the interactive CLI, and reading them in another order would change
  the order of the prompts.
- **Deviation: `Candidate` has `value` (the candidate as its source gives it: the text of a GF or a program) and
  `scope_kind`** instead of `gf: Distribution | Program`. The rule parses the text, as before, so a candidate that
  does not parse fails in the rule with the old message. The template source proves the fixed-point equation of
  each candidate while it synthesises it; `scope_kind` is the guarantee of that sub-analysis, which the rule takes
  over. There is no kind `superinvariant` yet: the LP source comes with rule PR 3.
- **Deviation: the extrapolation proposes from a run of `evt_iterate`** (its iterates), not from the task. It is
  still shown only; no rule consumes it.
- `requires_unconditioned` is now enforced by `Preset.run` before the parameters are read, from the flag the
  strategy is registered with; the strategies no longer call `require_unconditioned` themselves, so the flag the
  GUI reads and the check cannot drift apart. The order of the error and the prompts is the old one.
- `LoopStrategy` keeps its nine fields with one justified exception (a record of the registry); title,
  description, summary, outcome and the menu text are grouped in `StrategyTexts` (`strategy.texts.title`). The
  JSON of `GET /api/meta` and `prodigy strategies` is unchanged. An extension that constructs a
  `LoopStrategy` passes `texts=StrategyTexts(...)` (`docs/gui.md`).
- **Reporter (R).** `AnalysisContext.report(text, end=...)` is the `Reporter`: the session prints to the
  `sys.stdout` of the moment, so the CLI, the GUI's log (stdout captured per job) and `prodigy analyze --json`
  (stdout captured) get the text where they got it before. **Deviation:** the design note asked for "a callable;
  print or a no-op"; a method of the context reaches every rule through its `Frame` without a new parameter.
  `ai`, `invariant_synthesis`, `invariant_verification`, `exact/strategies`, `park` and `subinvariant` print
  nothing themselves (`tests/analysis/test_loop_strategy_roles.py`). The 17 `print` of `sandwich.py` stay for rule PR 3.
- `PoleVerdict` (`gf/rules/dominant_pole.py`) is a `Verdict[Witness]`: undecided with the reason, refuted with the
  negative coefficient as witness, proven. `prodigy.distribution.dominant_pole` no longer re-exports `PoleVerdict`.

### As implemented (rule PR 3, first part: fragments)
Rule PR 3 lands in five PRs, one after the other: the fragments (this part), the LP as a source with the sandwich
through the rules, the path after the loop, then the explicit side (C1) and the generating-function side (C2) of
the remaining sites. This part changes no result, message, certificate or log.

- **Fragments** (`language/fragments.py`): a `Fragment` names the constructs it accepts (the instruction classes,
  loops, `observe`, restricted expressions, where calls may stand). `outside(fragment, part)` returns the first
  construct outside it as `Outside(reason, node, instruction)` with the position of the innermost instruction
  (`span`); `check(fragment, part)` raises `UnsupportedProgram` with the reason. The search is in program order, an
  instruction before its expressions and those before its nested instructions, as `check_fragment` searched.
- Three named fragments replace three checks:
  - `TEMPLATE_CALCULUS`: the exact template calculus and the explicit semantics (`check_fragment` before);
  - `LOOP_FREE_BODY`: the loop bodies of lower induction (`check_fragment(structure_only=True)` before);
  - `WITHOUT_OBSERVE`: no `observe` at any depth, for `require_no_observe_in_body`, the lower-bound modes
    (`load_problem`, `problem_from_loop`) and `nested_inference/functions._has_observe` (`contains` and a
    `walk_instrs` search before).
- The syntax of the fragment (the operator sets, the sampling calls and their arity, `UnsupportedProgram`) is in
  `language`, which imports nothing from `analysis`; its semantics (`COMPARISONS`, `eval_expr`, `eval_number`) and
  the AST helpers of the calculus (`branches`, `split_program`, `negation`) stay in `bounds/fragment.py`.
- The same programs are accepted and the messages are identical: compared with the old checks on every part of the
  145 library programs and on 1500 generated programs (`tests/fuzzing/programs.py`), and
  `tests/language/test_fragments.py` checks the `observe` search against `walk_instrs` on the library.

## 5. Candidate sources

`Source = Callable[[LoopTask], Iterator[Candidate]]`, with `Candidate(kind: "invariant" | "subinvariant" |
"superinvariant", gf: Distribution | Program, origin: str)`. Sources only propose:
- **user**: the strategy parameter (`invariant`, `evt_invariant`, `evt_subinvariant`);
- **templates**: `exact/invariant_synthesis` (the template solver; `is_evt_fixed_point` filters, today's
  positivity filter is a cheap pre-filter);
- **LP**: `bounds/` (planner, `TemplateLP`, `egcalc`) proposes ν and the super-invariant. **The final check is
  `lower_induction`/`park` through the engines.** Then `verify_certificate`, `egcalc` and `explicit` are
  pre-filters and the planner; their correctness no longer carries soundness;
- **language model**: `ai_candidates` (validated text);
- **extrapolation**: `exploration.rational_guess` (today only shown).

## 6. One path after the loop

| today | what it does | in the layer |
|---|---|---|
| `LoopOutcome.guarantee.upper` + the session's upper track | a proven upper bound per state, carried through loop-free code | **stays**: the main path |
| `LoopOutcome.queries.bounds`/`values` (`_sound_query_bounds`) | bounds of the queries right after the loop | **stays as a justified special case.** The sandwich's `query_bounds` uses the complement trick (`Post(A) ≥ |L| − U(¬A)`) and per-query refined super-invariants of infinite mass. The upper track cannot express either (it needs a per-state upper bound of finite mass) |
| `auto._upper_query_bounds` | evaluates the queries on an upper bound of infinite mass | **merges into the same special case.** It is what the upper track would do if it accepted infinite mass for monotone queries. It moves to the query handler as "upper bound of infinite mass, monotone queries only" |
| `bounds/problem` (`split_program`, `queries_after`) and `sandwich._post` (epilogue) | the LP's own view of the program | **stays inside the LP source.** The strategy path has no epilogue (`problem_from_loop`); only the CLI `evt_sandwich` command uses one |

## 7. The measurement

**Question.** Can the final certificates of `evt_sandwich` be checked by the engines (Ψ through `evt_operator`, the
deciders of §2), so that `verify_certificate` (egcalc) becomes a pre-filter? How long does it take, and does it
agree?

**Method.**
- The 88 example programs with a loop ran with `evt_sandwich` on `main` (1407ae1), on SymPy and on GiNaC.
  `verify_certificate` was wrapped, so that each certificate it was asked about was also checked by the engine:
  - H is built with `factory.from_expr(calc.to_expr(numerator))`, and Ψ(H) with `evt_operator`.
  - Lower certificates check `nonneg(H)`, `nonneg(Ψ(H) − H)` and `finite_mass(H)`; upper certificates check
    `nonneg(H)` and `nonneg(H − Ψ(H))`.
  - `nonneg` is the chain as it can be assembled today: `decide_nonneg` (product form, by construction, mixed
    rational function), then `_positivity`. `finite_mass` is `exact_mass`, then `finite_mass`.
  - Each engine check had 60 s.
- The script is not part of the repository; the numbers are from one machine.

**Result.**

| | SymPy | GiNaC |
|---|---|---|
| programs (ok / error) | 88 (56 / 32) | 88 (56 / 32) |
| programs with certificates | 56 | 56 |
| certificates checked | 116 | 116 |
| engine agrees with egcalc | 102 | 113 |
| engine time: median / p90 / max | 0.013 s / 49.1 s / 60 s (timeout) | 0.004 s / 5.19 s / 10.1 s |
| engine time, total | 1284 s | 134.6 s |
| egcalc time: median / total | 0.0002 s / 0.68 s | 0.0002 s / 0.72 s |

The engine refuted no certificate that egcalc accepted, and egcalc rejected none of the final ones.

**Deviations, one by one.** The engine either timed out or returned undecided; it never disagreed. (The files are
named as they were then; since #561 the copies among them are one program each, e.g. `random_walk_counter`.)
- **Timeouts after 60 s, SymPy only** (11):
  - lower certificates of `inference/loopy/skip_random_walk`, `invariant_synthesis/random_walk_counter`,
    `lower_bounds/exact/escape_counter`, and of `sandwich/escape_counter`, `escape_noisy`, `rw_counter_1120`,
    `rw_counter_23`, `rw_counter_35` and `symmetric_noisy`;
  - upper certificates of `sandwich/escape_noisy` and `exact/lossy_retransmission`.

  In 8 of the 11, the time runs out before Ψ(H) is built: it goes to `from_expr` and the body's semantics on a
  numerator with hundreds of terms. The other three (the lower certificate of
  `invariant_synthesis/random_walk_counter`, both of `escape_noisy`) spend 46–59 s on Ψ. The deciders are not
  the cost.
- **Undecided on both engines** (3): the upper certificates of `inference/loopy/skip_random_walk`,
  `invariant_synthesis/random_walk_counter` and `lower_bounds/exact/random_walk_counter`. All three are the same
  super-invariant, `P / ((1 − c²)(1 − x²))`, with rates 1 and periods 2. Time: 6.5–6.8 s on GiNaC, 11–39 s on SymPy.
  - The cause is a **completeness gap in `to_product_form`** (exists on `main`). It factors the denominator over
    ℚ, so `1 − x²` becomes `(1 − x)(1 + x)`, and the factor `1 + x` has a negative rate. Each `1 − r·X^p` with
    `p > 1` and `r` a `p`-th power is rejected:
    - `to_product_form("x/(1-x^2)")` gives `None`;
    - `to_product_form("x/(1-x)")` gives the product form.

    egcalc keeps the denominator as it built it, so it never factors. Then `nonneg` falls through to
    `_positivity`, and the rational-function rules cannot decide a numerator of this size.
  - **Fix (PR 1):** recombine the linear factors of `1 − r·X^p` before reading the rates, or match the
    denominator against `∏(1 − r_i X_i^{p_i})` before factoring. This is a rule for the class "product form with
    periods > 1" and decides both ways.

**Conclusions.**
- **GiNaC can be the final check.** Its maximum of 10 s is in the range of the LP itself, and with the
  `to_product_form` fix all 116 certificates would be decided (expected, to be measured again in PR 3).
- **SymPy cannot, today.** One in seven certificates times out, mostly while building Ψ(H). So PR 3 makes the
  engine check final only with a fallback: if the engine check times out, `verify_certificate` decides as it does
  today. egcalc stays soundness-critical for exactly those cases, and the result says which check decided.
- **Decided: the fallback needs a cross-check.** A Hypothesis test in the style of `tests/fuzzing` draws random
  programs of the egcalc fragment and checks that egcalc's statement semantics (`GFCalculus.run` and `restrict`)
  gives the same coefficients as the engines (SymPy and GiNaC), on the same initial generating function. The
  fallback lands only together with this test: in PR 3 at the latest, preferably in PR 1.
- Whether a faster SymPy path for Ψ (e.g. building Ψ(H) in product form: H's denominator is a product of
  binomials, and the body's semantics on it is linear) removes the fallback is a separate question for PR 3. It
  does not block PRs 1 and 2.

## 8. The PR cut

**Decided: the order.** Each PR is branched from an up-to-date `main` after the previous one is merged, and each
goes against `main`:

| step | PR | content |
|---|---|---|
| 1 | A (#553) | the value types **G**, **X**, **S**, **W** |
| 2 | B, equivalence part | `equivalence/verdict`, `second_order`, `CheckOutcome`; introduces `Verdict` in `distribution` in the form rule PR 1 needs (§2) |
| 3 | rule PR 1 | obligations in `distribution` (below) |
| 4 | rule PR 2 | operators and rules, strategies as presets (below) |
| 5 | rule PR 3 | the LP as a source (below) |
| 6 | D | as assigned in the second P5b design note |
| 7 | E | as assigned in the second P5b design note |

The three rule PRs:

1. **Obligations in `distribution`.**
   - Content: `Verdict`, `decide_nonneg`, `decide_finite_mass`, `leq`, the rule classes moved from `analysis`
     (positivity, exp/log polynomial, the convergence criteria).
   - The three deciders of `analysis` call the chain; no strategy changes otherwise.
   - The `to_product_form` fix for periods > 1 (§7).
   - Preferably the cross-check of egcalc's semantics against the engines (§7). It is needed at the latest in
     PR 3.
   - Golden comparison on both engines. Each result that becomes stronger (a strategy that lacked a decider now
     proves it) is listed one by one with the decider that did it.
   - Results may only become stronger. A weaker one is a bug in the chain.
2. **Operators and rules, strategies as presets.**
   - Content: `rules/operators.py` and `rules/{kleene,park,lower_induction,exact_fixed_point,common}.py`.
   - The ten strategies become presets of source × rule × stopping × presentation; `LoopStrategy` keeps its
     fields and its justified exception.
   - Also: `_Iteration` (**I**), `Reporter` (**R**, the strategies stop printing), and the sites of `unrolling`,
     `exploration`, `park` and `exact/strategies`.
   - **Decided: this PR fixes the signature of `park` for both operator variants** (§3). They share the theorem
     (a pre-fixed point of the operator bounds the loop's semantics from above), but take different candidates:
     - Ψ, with a generating function as the candidate: the obligations `nonneg(I)`, `leq(Ψ(I), I)` and the series
       identity (§4);
     - Φ, with a program as the candidate (`cav_phi` + `second_order`): the obligation is the equivalence of the
       two programs that `second_order` decides.

     One entry point with the candidate's type deciding the variant, or two functions over one shared core: the
     PR decides, and states the reason. Either way, both return `RuleResult` with the same `Guarantee` (upper) and
     an `Evidence` that names the obligations of its variant.
   - Golden comparison: results and messages identical, except the listed improvements. The output of `print`
     moves to the `Reporter`, so the `log` field changes; it is compared separately.
3. **The LP as a source.**
   - `evt_sandwich` = LP source + `lower_induction` + `park` through the engines. `verify_certificate` becomes the
     pre-filter.
   - Also: the remains of C1/C2 (**L**, **F**, **O**, `LPSystem`, `LPStats`, `Executor`; the records
     `Exploration`, `VariableProfile`, `LoopProblem`, `TemplateLP`, `Certificate`, `SandwichResult`; the sites
     of `explicit`, `parameters`, `egcalc`, `synthesis`, `sandwich`, `bounds/strategies` and `subinvariant`).
   - A certificate the engine refutes is rejected. One whose engine check times out falls back to
     `verify_certificate` (§7, §10), and the result names the deciding check. The expectation from §7: no result
     changes; the certificates decided by the fallback are listed one by one.
   - The fallback requires the cross-check of egcalc's semantics (§7); if PR 1 did not bring it, this PR does.

Each PR: the golden comparison on the 88 loop examples (`evt_synthesis`, `evt_sandwich`, the default) on both
engines. For PRs 2 and 3, also the certificate comparison: the same certificates are accepted, or the difference is
listed.

## 9. Leftover search for `heuristics/positivity` → `distribution/gf/rules/positivity`

Found today (to be changed in PR 1):
- **Code:**
  - `analysis/config.py:17, 85` (`positivity_heuristic` field and import);
  - `analysis/tools.py:29, 55`;
  - `loops/invariants/exact/heuristics/strategies.py` (32 uses);
  - `exact/strategies.py`, `invariant_synthesis.py`;
  - `bounds/subinvariant.py:63–70` (also the message "positivity heuristic of Prodigy");
  - `heuristics/positivity/*` itself (8 modules).
- **Front ends:**
  - `cli/group.py:9, 26, 33, 66, 98` (`--pos-heuristic`);
  - `cli/commands.py:85`;
  - `web/requests.py:187, 194`;
  - `web/app.py:150` (`positivity_heuristics` in the meta data);
  - `web/static/app/setup.js:608–609` ("Positivity heuristic" row);
  - `web/static/app/run.js:122` (`positivity_heuristic` request field).
- **Tests:**
  - `test_positivity_heuristics.py` (16);
  - `test_synthesis_strategies.py` (22);
  - `test_protected_parses.py`, `test_template_solver.py`, `test_synthesis_guards.py`,
    `test_fixed_point_check.py`;
  - `tests/web/test_app.py`.
- **Docs:**
  - `docs/gui.md:537` and the API table;
  - `docs/source/development.md:66`.

**Decided, as recommended.** The user-visible option (`--pos-heuristic`, the GUI row, the API field
`positivity_heuristic`) selects which rule *filters synthesis candidates*. It is not part of the proof.
- The option and its API name stay.
- The GUI row is relabelled, in substance "Positivity rule for the candidate filter". This is a GUI change: it
  follows the `apple-design` skill and is checked in the built-in browser (light and dark, 1400, 700 and 375 px).
- The old CLI name stays as an alias for one release (superseded: v0.7.0 removed `--pos-heuristic` without an
  alias, `design-measure.md` §7).
- The modules move without a shim, since all importers are in the repository.

## 10. Changes to the assignment of the second P5b design note

None. The rule PRs take exactly what the note assigns to "rule PR 2" and "rule PR 3". §8 lists it again.
`explicit`, `parameters` and `egcalc` do not disappear. The measurement (§7) decides whether egcalc stays
soundness-critical:
- the engine check is the final check where it finishes: on GiNaC always, on SymPy for six certificates in seven;
- `verify_certificate` stays as the pre-filter and as the fallback when the engine check times out. There egcalc
  remains soundness-critical, and the result names the check that decided.

PR 1 also gets the `to_product_form` fix for periods > 1 (§7). It is part of the `nonneg` chain.

## 11. Findings from checking the code

- **`first_negative` and `mass` are not in `egcalc`.** They are in `distribution/gf/rules/product_form.py`
  (`ProductFormSeries`, which `GFCalculus` subclasses). `decide_nonneg`'s first step uses the same code. Only the
  **statement semantics** (`GFCalculus.run`, `restrict`) is egcalc's own. So the second, less tested
  implementation is the semantics, not the sign check (hence the cross-check of §7).
- **Ψ is built five times** (§3); `unroll`/`mass_threshold` build it in exit-part form.
- **`evt_iterate` passes `error_prob` into the body** where the other Ψ builders pass zero. This is equivalent
  under `_require_unconditioned`, but it is a sixth variant.
- **"`observe` allowed" covers two conditions:**
  - before the loop: `_require_unconditioned`; `requires_unconditioned` is only the GUI's flag for it;
  - in the body: `subinvariant.py:94`, for lower induction only.
- **`scope.kind` is not handled in `evt_subinvariant`.** This is correct: its fragment check forbids nested loops.
- **`unrolling._finite_mass` is not a decider** of `finite_mass` for candidates. It reads the mass of a measure for
  the fixed-point test.
- **`mass_threshold` calls `_mass` without the guard of `unroll`** (recorded on #552, like the
  `to_product_form` gap of §7 and the planner's time limit below). The same holds for
  the captured mass (`iteration._captured`, `iteration.captured.mass()`) in its loop condition.
- **All positivity "heuristics" are sound, but `IterateTermsHeuristic` only because it says `True` only for
  finite series.** The move must keep that guard (§2).
- **The positivity option is user-visible** (CLI, GUI, API), so the move is not internal (§9).
- **`query_bounds` is more than a third path.** The complement bounds and the per-query super-invariants of
  infinite mass are information the upper track cannot carry (§6).
- **The time-limited exploration of the planner** (`explicit.run(time_limit=…)`) makes the LP's parameters depend
  on machine load. The JSON comparison of #553 saw a decay estimate change in the last digit. GiNaC's term order,
  which made that comparison need a fixed hash seed, is #554. Soundness is
  unaffected, since the certificates are checked, but the LP source is not reproducible. With the LP as a pure
  source this matters less, but the golden comparison has to allow for it.
