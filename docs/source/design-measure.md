# Measures and generating functions: the core abstractions of `prodigy/distribution`

Design for #572 and the v0.7.0 code-quality pass, with the v0.8.0 consumers (#559) in view. Written against
`main` at `3f20c3e3` (4 December 2026) and revised the same day with the maintainer's decisions: seventeen on the
open questions of the first version, five on those of the second, and ten from the naming round and its
follow-up (§6, §8.1, each marked "Decided:"). The design is complete: no question is open (§8.2). Design only: no
code was changed.

Notation: `μ`, `ν` are measures on the states `ℕ^k`; `f`, `g`, `H`, `I` are generating functions; `[G]f` keeps
the coefficients of the states that satisfy the guard `G`; `⟦B⟧` is the forward semantics of the loop body `B`;
`mass(μ)` is the total weight of `μ`. "Closed form" means an expression whose power series at 0 has the
coefficients; "product form" means `P / ∏ᵢ (1 − rᵢ·Xᵢ^pᵢ)` with a polynomial `P`, rational rates `rᵢ` and
periods `pᵢ` (eventually geometric coefficients). `ℓ¹` is the set of functions whose coefficients are absolutely
summable. The occupation times of a loop are the expected numbers of visits of its head per state (today
"expected visiting times", EVT). Ψ is one step of them (`occupation_time_step`, today `evt_operator`), Φ the
one-step unfolding of a loop with a program as its rest (`second_order_step`, today `transformer`). Citations of
theorems refer to arXiv:2612.02006, which #559 cites.

---

## 0. Summary

**The problem.** One class, `Distribution` (implemented by `PGF`, implemented by the engines `SympyPGF` and
`GinacPGF`), stands for six different kinds of objects: program measures, measures of occupation times with
mass above 1 or infinite, proven upper bounds, second-order test functions, templates with unknown
coefficients, and signed differences. Which kind an object is, is known only at run time, from a context
variable (`known_convergent_series`) and a per-object flag (`declare_finite_measure`). Beside it, the statement
semantics is implemented three more times in `analysis` (egcalc, `explicit`, the counter operators), each with
its own arithmetic or representation, and the loop rules reach past the interface into proof chains and into
egcalc.

**The design (decided).**

- **One semantics.** Every statement denotes one linear map on coefficients. Applied to a measure it is the
  program's semantics; applied to a signed generating function it is the same map. The only difference is a
  side condition: the operations that sum coefficients (eliminating a variable, assignments that merge states
  such as `x := 0`, `x := x % 2`, monus) are always defined on non-negative series, possibly with value ∞, but
  need absolute summability on signed functions (§4.0). There is no second semantics.
- **`Measure`** is the interface the analysis works with: non-negative, mass finite or infinite, with the
  statements as methods (`assign`, `restrict`, `split`, `sample`, `mix`, …), results (`mass`, `mass_of`,
  `integral`, …) and three-valued verdicts (`is_less_or_equal`, `is_equal`, `has_finite_mass`,
  `is_zero`). There is one `Measure` type; what is known about its mass is a value on it.
- **`GeneratingFunction`** (today's `PGF`, renamed in v0.7.0) is a function `ℕ^k → ℝ` of any sign, held in
  one representation on one engine. It carries the shared case analysis and the proof chains, the signed
  arithmetic (`-`, `scale` by any number, `times`) and the verdicts on signs (`is_non_negative`, later
  `is_absolutely_summable` for #559). Its implementations are the closed forms on SymPy and on GiNaC (`SympyGF`,
  `GinacGF`) and, new, the product form on FLINT (today's egcalc).
- **A `GFMeasure` has a `GeneratingFunction`**; neither type inherits from the other. Being a measure is
  established by induction: the initial objects are measures by definition (the families, zero, Dirac, the
  second-order test functions) or by the input check; every statement maps measures to measures; any other
  function becomes a measure only through a proven non-negativity verdict.
- **Statements, queries, loops and proof rules take measures only** (decision 14). A generating function may propose or
  refute, and only a measure proves: the formula of a candidate goes through a loop body in exactly one function, which
  gives a formula back (`step_of_candidate`, §4.10).
- **Verdicts are three classes, `Proven`, `Refuted` (always with a witness) and `Undecided` (with a reason)**,
  none of which has a truth value: `if verdict:` raises `TypeError`, and mypy's `strict_equality` catches
  `verdict is True`. Code reads them with `match` or with `.proven`.
- **Named methods are the API; operators are shorthand for them.** `+` adds, a number times a measure scales
  it, `-` exists only on generating functions, `<=` and `<` return verdicts (measures are only partially
  ordered), and `==` is ordinary structural equality returning `bool`.
- **Results are expressions of the language** (the AST of `prodigy.language`), not strings. The language gains
  the elementary functions, `min`, `max` and the constant `pi`. Where it still cannot express a result (an
  undefined value, a root of a quintic, a special function, a complex root of unity), the result says so
  explicitly (`not representable in the language: <construct>`); §5.7 lists the gaps. Every result is printed in
  `.ppy` syntax, the same text on both engines (decision 19, revised).
- **egcalc becomes the product-form backend.** The update path through temporary variables leaves the product
  form even when its result is in product form, so the shared code first recognises the *shape* of an
  assignment or guard (shift, constant, monus by a constant, one-variable relation, residue class, …) and calls
  a *shape hook*. The closed forms get defaults built from today's hooks (byte-identical output); the product
  form implements the shapes natively and declines the rest with a reason, which ends in "not implemented"
  naming the construct. It also learns geometric sampling inside a loop body, the one change of v0.7.0 that
  may strengthen results. The linear program becomes a candidate generator (`LinearProgramSearch`); the rules
  `upper_bound_by_superinvariant` and `lower_bound_by_finite_subinvariant` decide its candidates through the
  interface. There is no re-check on SymPy or GiNaC; differential tests compare the backends.
- **Names say what a thing does (decisions 23 to 32, §6).** Rules are named `<result>_by_<property of the candidate>`
  (`kleene` → `lower_bound_by_iteration`, `lower_induction` → `lower_bound_by_finite_subinvariant`, `park` →
  `upper_bound_by_superinvariant`); candidate generators after how they search; strategies after their method,
  grouped in the CLI and the GUI by the result they guarantee (upper, lower or two-sided bound, exact). "Occupation
  time" replaces "EVT" and "expected visiting times" everywhere. The exact fixed point is no rule of its own: its
  strategy applies the upper and the lower rule to the same candidate, and equal bounds are exact. Old names fail
  (decided: no deprecation period, §7.1); the release notes list old → new. On the command line each strategy also has a short form (`lps` for
  `linear-program-search`, `iter` for `iterate`; decision 32); names are hyphenated and commands are single words
  (decision 34).

**Migration.** Fifteen PRs in v0.7.0 (§7), each against `main` and proven unchanged by `make golden`, with two
kinds of exception: the two naming PRs change names in the output and nothing else, which golden proves after
applying their rename map; the product-form PR may strengthen results (a loop that gets bounds where it was
`unknown`), and only that, each difference listed. The types come first: the renames (`PGF` →
`GeneratingFunction`, `SympyPGF` → `SympyGF`, `GinacPGF` → `GinacGF`, the package `pgf/` → `gf/`), the loop
names and the type split land before the product-form backend and rule PR 3b of #552, which are then built on
the new types and names. The deprecated alias `GeneratingFunction = SympyPGF` is removed in its own PR before
the rename, so the name never has two meanings at once and old callers fail with an `ImportError` instead of
silently getting the new class. Deferred to v0.8.0: removal of `Distribution`, mass knowledge per object,
the reordering in `upper_bound_by_superinvariant`, real superinvariants from the language model, #559, the
product form as a representation the user can choose, on the user's engine, and the decision whether results
are printed in `.ppy` syntax.

**Why not the sketch `SympyMeasure(Measure, SympyGeneratingFunction)`** (alternative A, §4.1): every inherited
method of the generating-function class is callable on the measure, and those that return `Self` type a signed
result as a measure (`m.scale(-1)`, `m - n`); shared code that builds results with `type(self)` or
`self.factory()` builds measures from signed expressions; measure-preserving binary operators cannot narrow
their parameter type (Liskov), so every backend needs overloads; and the classes grow as backends × 2.
Composition keeps what is right in the sketch (SymPy code lives in a SymPy class; the measure semantics is free
of SymPy) and replaces "is a" by "has a".

---

## 1. Current state, from the code

The names in this section are those on `main`; §6 gives the decided ones.

### 1.1 The classes

```
CommonDistributionsFactory (10 factories)      Distribution (50 methods; distribution.py)
                     ▲                                 ▲
                     └──────────────┬──────────────────┘
                                PGFHooks     pgf/hooks.py      17 abstract computer-algebra hooks
                                    ▲
                                PGFBase      pgf/base.py       verdicts via ClosedForm.of, mass, marginals,
                                    ▲                          convergence obligations, approximation
                              PGFFiltering   pgf/filtering.py  case analysis of filter, Pr, Ex
                                    ▲
                              PGFUpdating    pgf/updating.py   case analysis of update, monus, //, iid
                                    ▲
                                   PGF       pgf/pgf.py        the factories through the sampling table
                                 ▲     ▲
        SympyPGF(SympyTerms, PGF)       GinacPGF(PGF)          the engines: computer-algebra hooks only; each
        alias GeneratingFunction        aliases FPS, ProdigyPGF    is its own factory; aliases "until v0.8.0"

Outside the hierarchy, each with its own arithmetic or representation:
  ProductFormSeries   pgf/rules/product_form.py           Fraction dicts; positivity box, mass, first moment
  GFCalculus          analysis/loops/invariants/bounds/egcalc.py   (ProductFormSeries) + its own statement semantics
  RationalGF          kernel/rational.py                  FLINT fmpq_mpoly pairs, reduced after every operation;
                                                          one user: pgf/rules/exponential_series.py
  explicit.Measure    analysis/loops/invariants/bounds/explicit.py  Dict[State, Any] tables, Fraction or float
  the simulator       samples; shares only the reading side
```

The 50 methods of `Distribution`, by group (the full list with new homes is §5):

- arithmetic and comparison: `+ - * /` with `Operand = Union[Distribution, str, int, float]`; `==` (true only
  with a proof: the SymPy engine decides by exact cancellation, `provably_equal`; the GiNaC engine compares the
  expressions structurally and also accepts a string); `decide_equal → Optional[bool]`;
  `decide_le`, `decide_lt → Optional[bool]`; `decide_le_verdict → Verdict[NegativeCoefficient]`; `<=`, `<`
  (raise `UndecidedComparisonError` when undecided); `decide_nonneg(rule) → NonnegVerdict`;
  `decide_finite_mass() → MassVerdict`. The classes define `__eq__` without `__hash__`, so they cannot be keys
  of a dict or members of a set;
- kinds: `is_zero_dist` (syntactic), `is_provably_zero` (with the engine's equality), `is_finite` (finite
  *support*), `has_non_finite_value`, `declare_finite_measure`;
- queries returning `str`: `get_probability_mass`, `get_probability_of`, `get_expected_value_of`, `get_state`;
  `normalize`, `approximate`, `approximate_unilaterally`, `query_marginal`;
- names: `get_variables`, `get_parameters`, `get_symbols`, `get_fresh_variable`, `set_variables`,
  `set_parameters`;
- semantics: `filter`, `filter_state`, `update`, `update_iid`, `marginal(method)`, `checked_marginal`,
  `finite_support`, `without_computed_terms`, `hadamard_product`;
- static helpers: `evaluate`, `evaluate_condition`; plumbing: `factory`, `copy`, `__iter__` (canonical order,
  #444), `__str__` (the engine's text), `native_coefficients`, `_engine_text`, `_decided`.

The hooks of `PGFHooks`: `_series_expression`, `_probability_mass`, `_normalize`, `_sympy_expression`,
`_from_sympy_expression`, `_exhaustive_search`, `_filter_relation`, `_arithmetic_progression`,
`_find_symbols`, `_update_var`, `_update_sum`, `_update_scaled`, `_termwise`, `_update_subtraction`,
`_compose_iid`, `_marginal`, `_with_names`. The written rule (`architecture.md`, "Case analysis and engine
hooks"): a hook does not branch on the program, does not choose between cases and does not raise "not
implemented"; it returns a result or says the computer algebra cannot do it, and `PGF` decides.

Today's `Verdict` (`values.py`) is one frozen dataclass with `value: Optional[bool]`, `reason` and an optional
`witness`; its constructor refuses a refutation without a witness. Its constructors are the class methods
`Verdict.proven(…)`, `Verdict.refuted(…)` and `Verdict.undecided(…)` (57 calls in `prodigy/`), and about twenty
places test `.value is True`, `is False` or `is None`.

### 1.2 What a `Distribution` object stands for today

| Kind | Created by | Sign | Mass | How the code knows |
|---|---|---|---|---|
| Program measure | instruction handlers on the input | ≥ 0 by induction: the input is checked, statements keep measures | ≤ 1 | `known_convergent_series(True)` (the analysis default) |
| Expected visiting times: iterates `H_N`, invariants `I`, sub-invariants `ν` | `kleene`, `exact_fixed_point`, `lower_induction`, candidate sources | iterates ≥ 0 by induction (Ψ keeps measures); candidates unproven | finite, may exceed 1, may be infinite | `known_convergent_series(False)` in `evt_subinvariant`; `sub_analysis` |
| Proven upper bounds `U` | Park induction, the sandwich; carried by `upper_track.py` | ≥ 0 (proven) | finite, may exceed 1 | replay under `known_convergent_series(True)` |
| Second-order test functions `1/(1 − s·x)` | `loops/invariants/second_order.py` | ≥ 0 | infinite | run under `known_convergent_series(False)` |
| Templates with unknown coefficients | `invariant_synthesis.py` | unknown | unknown | coefficients are parameters |
| Signed differences | `phi - invariant` (`invariant_verification.py`), `Ψ(ν) − ν` (`lower_induction.py`), `image - invariant` (`leq`) | any | – | nothing: the same class |

The residuals `Ψ(H) − H` of the linear program's templates (`bounds/synthesis.py`) are signed as well, but they are
`Fraction` dicts of egcalc, not `Distribution`s. Conversely, the else-parts `state.dist - sat_part`
(`ite_handler`, `observe_handler`) and `exit_part` are measures computed by a subtraction: non-negative because
`μ − [G]μ = [¬G]μ`, while nothing in the type says so.

Consequences for the design: (a) a measure may have infinite mass, so finite mass is a property to prove, not
part of the type; (b) statements are applied today to objects that are not measures (templates, unproven
candidates), so they must stay applicable to generating functions; (c) the mass knowledge is a run-time
typestate; making it a property of each object changes behaviour and is measured before it lands (decision 3,
§8).

### 1.3 Who calls what

```
front ends (cli, web)            analysis                                         distribution
──────────────────────           ───────────────────────────────────────────      ─────────────────────────────────────
config.factory.from_expr/one ──▶ session ─▶ analyzer ─▶ HANDLERS ───────────────▶ Distribution API
cli/proofs.py: == on marginals                │     │   ├ counter_operators ────▶ pgf.rules.exp_polynomial, equality
                                              │     │   │  (θ operator, integrals; SymPy text round trip)
                                              │     │   ├ state_dependent ──────▶ finite_support, filter_state, sympify
                                              │     │   ├ query_handler: variance and covariance in SymPy
                                              │     │   └ sample_handler ───────▶ factory families, finite_measure
                                              │     └ condition_distribution: dist / (one − error); sympify
                                              ├ loops/presets ─▶ rules: kleene, park, lower_induction, exact_fixed_point
                                              │                    ├ ClosedForm.of + decide_* ────▶ pgf.rules.obligations
                                              │                    ├ converges_on_unit_polydisc(str(I)) ▶ pgf.rules.unit_polydisc
                                              │                    └ lower_induction.exact_mass ──▶ egcalc + to_product_form
                                              ├ invariant_verification / invariant_synthesis: sympy.solve(sympify_distribution(…))
                                              └ loops/invariants/bounds: TemplateLP, verify_certificate, evt_sandwich
                                                       └──────────────▶ egcalc.GFCalculus.run (own statement semantics)
```

Call sites of interface methods (grep on `3f20c3e3`, approximate; a few hits may be other methods of the
same name; "–" where the hits are mostly other methods, e.g. `dict.update`, or were not counted):

| Method | analysis | cli, web | distribution |
|---|---|---|---|
| `get_probability_mass` | 25 | 0 | 0 |
| `update` | 26 | – | 2 |
| `from_expr` | 20 | 6 | 11 |
| `marginal` | 19 | 2 | 0 |
| `filter` | 14 | 0 | 17 |
| `is_zero_dist` | 13 | 0 | 5 |
| `get_expected_value_of` | 10 | 0 | 0 |
| `one` | 9 | 3 | – |
| `set_parameters` | 9 | 0 | 9 |
| `get_fresh_variable` | 8 | 0 | 6 |
| `finite_support` | 7 | 0 | 5 |
| `filter_state`, `set_variables` | 6 each | 0 | 2, 5 |
| `is_provably_zero` | 5 | 0 | 2 |
| `get_probability_of`, `is_finite`, `copy`, `factory()` | 4 each | 0 | – |
| `checked_marginal` | 3 | 0 | 4 |
| `decide_equal` | 2 | 0 | 3 |
| `decide_nonneg`, `decide_finite_mass`, `declare_finite_measure`, `get_state`, `update_iid`, `evaluate_condition` | 1 each | 0 | – |
| `decide_le`, `decide_lt`, `decide_le_verdict`, `normalize`, `hadamard_product`, `approximate` | 0 | 0 | internal only |

Until PR 8, the arithmetic operators were used throughout: `state.dist - sat_part` (if, observe), `dist * "0"` (zero of
the same shape), `lhs.dist * prob + rhs.dist * f"1-({prob})"` (choice), `dist / str(valid)` (conditioning),
`distribution + frame.run(…).dist` (Ψ). No code in `prodigy/` sorts distributions or takes their `min` or `max`
(a grep for `sorted`, `.sort`, `min`, `max`, `heapq` and `bisect` finds only variable names and masses).

Imports of `distribution` internals from `analysis` and the front ends: `distribution.equality` 9,
`product_form` 3, `finite_measure` 3, `heuristics_factory` 3, `obligations` 2, `display` 2,
`coefficient_stream` 2, `values` 2, and one each of `pgf.sympy.settings`, `pgf.sympy.engine`,
`pgf.ginac.engine`, `unit_polydisc`, `positivity.*`, `linear_guards`, `exp_polynomial`, `errors`,
`engine_text`. Thirty modules of `analysis` import SymPy.

### 1.4 The leaks: semantics and mathematics in `analysis`

- `instructionhandler/counter_operators.py`: the Euler operator θ, `apply_operator` with `integral_from_zero`
  (`pgf/rules/exp_polynomial.py`), `uniform_up_to`, `apply_ratio`; results go back through SymPy text
  (`sympify_distribution` → `_back` → `factory().from_expr`). This is distribution-level mathematics for
  state-dependent probabilities.
- `instructionhandler/state_dependent.py`: `split_states` over `finite_support` and `filter_state`,
  `nonzero_state`, `checked_probability`; `sympify_symbolic_string`.
- `instructionhandler/query_handler.py`: variance and covariance computed in the handler
  (`sympy.simplify(mass - 1) != 0` → "not implemented", then `E[xy] − E[x]E[y]` on parsed strings).
- `instructionhandler/sample_handler.py`: sampling as `marginal(variable, EXCLUDE) * factory.geometric(…)`;
  imports `check_probability_generating_function` from `finite_measure`.
- `instructionhandler/ite_handler.py`, `observe_handler.py`: the else-part as a signed subtraction
  `state.dist - sat_part` on a measure.
- `analyzer.condition_distribution`: `dist / (one - error_prob)`; `_provably_positive` via
  `sympify_engine_string`.
- `loops/rules/common.py`: `nonneg` and `finite_mass` call `decide_nonneg`/`decide_finite_mass` on
  `ClosedForm.of(…)` directly and swallow exceptions; `series_identity` passes `str(invariant)` to
  `converges_on_unit_polydisc`.
- `loops/rules/lower_induction.py`: passes `str(invariant)` and `str(difference)` to the obligation chains, so
  the engine object is lost; `exact_mass` imports `GFCalculus` and `to_product_form`; `_residual` uses
  `sympy.Min`.
- `loops/invariants/exact/invariant_verification.py`, `invariant_synthesis.py`, `solver/sympy_solver.py`:
  `sympy.solve(sympify_distribution(invariant - phi), …)`, `ratsimp`, text round trips
  (`str(…).replace("**", "^")` → `from_expr`).
- `loops/invariants/bounds/egcalc.py`: a second implementation of the statements (`GFCalculus.run`), see §1.5.
- `upper_track.normalized`: comparisons of parsed masses.

### 1.5 One semantics, five implementations today

| Where | Representation | Engine | Used for | Soundness-critical |
|---|---|---|---|---|
| `pgf/filtering.py`, `pgf/updating.py` (+ handlers) | closed form | SymPy or GiNaC | every analysis | yes |
| `bounds/egcalc.py`: `GFCalculus.run`, `restrict`, `assign`, `decrement` | product form | Python `Fraction` dicts | residuals of the linear program, `verify_certificate`, `evt_sandwich`, `lower_induction.exact_mass` | yes (certificates) |
| `bounds/explicit.py`: `apply`, `run_state`, `Exploration` | finite weight tables | `Fraction` or float | parameter planning (`parameters.py`), validation, the unrolling baseline | no (proposals only) |
| the simulator | samples | float | GUI simulation, fuzz comparison | no |
| `instructionhandler/counter_operators.py` | closed form via SymPy text | SymPy | state-dependent probabilities | yes |

All five compute the same linear maps (§4.0) on different representations. `loop-rules.md` §3 adds that Ψ was
built five times; rule PR 1 of #552 reduced that to `evt_operator`.

### 1.6 The loop rule layer, the obligations and egcalc

- **Rules** (`loops/rules/`): `kleene` (lower bounds from iterates), `park` and `park_program` (upper bounds),
  `lower_induction` (lower bounds from a sub-invariant), `exact_fixed_point` (both). `operators.py` has
  `evt_operator` (Ψ), `exit_part`, `loop_step` and `transformer` (Φ, `cav_phi`). `common.py` has
  `Obligation(name, verdict, reason)`, `Evidence`, `RuleResult(guarantee, evidence)`, `body_allows` (which
  body guarantees each rule tolerates), `require_unconditioned`, `require_no_observe_in_body`.
- **Presets** (`loops/presets.py`): a strategy is a candidate source (user, templates, language model,
  extrapolation; the linear program follows with rule PR 3), a rule, a stopping policy and a presentation.
  `Candidate.value` is typed `Any`.
- **Obligations** (`pgf/rules/obligations.py`): `ClosedForm(source, expression, distribution)` built by
  `ClosedForm.of`. `decide_nonneg` tries, in order: product form, polynomial, by construction, exp/log
  polynomial, independent factors, rational-function rules, finite measure; then again in lowest terms; then
  the engine's first coefficients (`SEARCH_COEFFICIENTS = 20`) for a refutation. `leq` tries `decide_equal`,
  then `nonneg` of the engine's difference, then `dominates_finite`. `decide_finite_mass` tries product form,
  factors, exp/log, Pringsheim; its precondition is that the caller has proven non-negativity.
- **egcalc** (`bounds/egcalc.py`): `GFCalculus(ProductFormSeries)` with `restrict_pred` (needs the modulus
  to divide the period `pᵢ`), `restrict` (Boolean structure, comparisons affine in one variable via
  `linear_form`, `x % m = c`), `run` (skip, abort, observe, choice, if, assignment) and `assign`: sampling
  (`geometric(q)` only if `1 − q` is the rate of the variable's factor with period 1; `unif`, `bernoulli`,
  `binomial` as finite point masses), monus `x - k`, `x := c`, `x := x + k`, `x := a·y + b` (`y` without a
  geometric factor), `x := x + Σ aⱼ·yⱼ` (finite `yⱼ`); everything else raises `UnsupportedProgram`.
  Its users: `synthesis.TemplateLP` (residuals of the basis numerators), `verify_certificate`
  (`first_negative`, Ψ, mass), `sandwich.evt_sandwich`, `lower_induction.exact_mass`.
- **The linear program runs the body once per basis numerator.** `TemplateLP.__init__`
  (`synthesis.py:155–162`) builds one numerator per basis element and calls `calc.run(body, …)` for each, so a
  template with `n` unknown coefficients costs `n` runs of the body. The loop's input must be in product form
  (`problem.py`, `problem_from_loop`: otherwise `UnsupportedProgram`), its rates are forced on the template
  (`forced_rates`), and geometric sampling inside the loop body is rejected ("only supported before the
  loop").
- **Costs** (`loop-rules.md` §7, and the notes for rule PR 3b): on the 88 example programs with a loop, the
  closed-form engines took 1284 s (SymPy, with 11 timeouts at 60 s, mostly while building Ψ(H)) and 134.6 s
  (GiNaC) to check the 116 certificates; egcalc took 0.68 s and never disagreed with them. The causes: SymPy's
  constructor cancels every intermediate result (`_is_finite_function` → `_cancel`, #569), monus computes a
  marginal with `sympy.limit` (#570), and the obligation chains re-parse GiNaC's text for every obligation
  (#571).

### 1.7 Names that do not say what they mean

`Distribution` (also signed functions and expected visiting times), `PGF` (not about probabilities when signed
or for expected visiting times), `decide_*` (sounds like a total decision procedure; it is three-valued), four
forms of comparison (operators, `decide_le`/`decide_lt`, `decide_le_verdict`, the obligation functions), `==`
(proof-backed on one engine, structural on the other), `is_finite` (finite support, not finite mass),
`is_zero_dist` beside `is_provably_zero`, `filter` (a restriction), `update` (an assignment), the `get_`/`set_`
prefixes, `factory()`, `GeneratingFunction` (an alias of `SympyPGF`), `GeneratingFunctionSettings` (the SymPy
engine's settings), `explicit.Measure` (a dict alias), `ClosedForm` (the SymPy form of an object for the proof
chains), `known_convergent_series` (a switch meaning "the objects of this computation are finite measures by the
semantics"), `egcalc` (the product-form calculus), `cav_phi`.

In the loop layer, rules carry the names of mathematicians (`kleene`, `park`) and operators and strategies
abbreviations (`evt_operator`, `evt_invariant`, `evt_synthesis`, `evt_subinvariant`, `evt_sandwich`,
`evt_iterate`); `lower_induction` and the linear program write Ψ as `Phi`, which elsewhere is the second-order
step; and one strategy is two classes, `Preset` and `LoopStrategy`.

`architecture.md` still says "We have no second representation and none is planned"; #572 plans one.

---

## 2. Requirements

- **Soundness.** Verdicts are three-valued; "refuted" needs a witness, otherwise undecided. Measures exist by
  induction (§4.2): the initial objects are measures by definition (the families, zero, Dirac measures,
  second-order test functions) or by the input check; every statement maps measures to measures; any other
  function becomes a measure only through a proven non-negativity verdict. Mass knowledge is never assumed
  silently. Symbolic parameters: a measure with parameters is non-negative for every admissible value of them
  (the values for which the program is well-defined, e.g. probabilities in [0, 1]), as today.
- **Signed generating functions (#559, v0.8.0).** Residuals and signed candidates are generating functions,
  not measures. Statements apply to them under the side condition of §4.0: the rule proves `ℓ¹` first
  (Theorem 14: a reduced denominator without zeros on the closed unit polydisc), and it uses the closed-form
  computation only for the loop-free bodies of the fragment that #559 adds to `language/fragments.py`, for
  which Theorem 21 proves that the closed forms compute the signed semantics. An `ℓ¹` fixed point `I = Ψ(I)`
  implies positive almost-sure termination and an exact result (Theorem 16), so its exit part `[¬G]I` is a
  measure by that theorem although `I` itself may be signed.
- **Occupation times and other measures with mass above 1 or ∞** use the same `Measure` interface;
  finite mass is a verdict (`has_finite_mass`), not an assumption.
- **egcalc is a backend behind the interface** (#572): no implementation of the statements in `analysis`;
  fragment membership from `language/fragments.py`; conditions that depend on the denominator `D` end in "not
  implemented" naming the construct; differential tests against the closed forms; the linear program and the
  certificate check use it through the interface. No permanent third semantics: whether SymPy or GiNaC can
  replace the product form after #569–#571 must remain a switch and a measurement (`architecture.md`, T14
  step 3).
- **The engine architecture rule.** Case analysis (support splits, their order, zero mass, what is
  computed or "not implemented") lives in shared logic; backends implement small operations; a hook does not
  branch on the program and does not raise "not implemented" — it returns a result or declines.
- **Layering.** `distribution` and `language` import nothing from `analysis` (`tests/test_layering.py`).
  New: the handlers and the rules import neither SymPy nor the generating-function package
  (`prodigy.distribution.gf`, today `pgf`).
- **Untrusted text** (GUI input, model answers, CLI expressions) is validated by the parser or the allowlist
  before SymPy reads it; the interfaces take AST expressions or typed values, not strings, wherever the value
  comes from a program; results are AST expressions (decision 6).
- **Output unchanged.** GUI, CLI and JSON output byte for byte (`make golden`), on both engines; every
  v0.7.0 PR is behaviour-preserving, with two kinds of exception. The two naming PRs change names in the output
  (strategy and rule names, obligation labels, the words of messages) and nothing else; golden compares after
  applying their rename map (decisions 23 to 30, §7.3). The product-form PR may strengthen results — a loop
  that gets bounds where it was `unknown` — and lists each such difference (decision 22). Any other difference
  blocks the merge.
- **Typing.** No reflexive `Any` (today `Candidate.value: Any`); mypy stays clean with
  `disallow_untyped_defs` and, new, `strict_equality`. `mypy.ini` lists SymPy under `ignore_missing_imports`,
  so the design does not rely on SymPy's types: the typed boundary is the project's own value types and the AST.
- **Deprecations.** None for the renames (decided: no deprecation period, §7.1): old names, strategy names,
  commands, options and module paths (#511, `prodigy.distribution.pgf`, `prodigy.pgcl`) fail with the usual error,
  and the release notes list old → new. The deprecated `Distribution` interface (PR 11, PR 15) and the `.pgcl`
  format (#432, #433) are not renames and keep their plans.
- **Performance.** No regression; the cut must let #569–#571 be fixed in shared logic (fewer temporaries,
  one SymPy form per object); the linear program through the generic handlers aims at today's speed
  (decision 17).
- **Rules for classes.** Every justification in the design (why an operation keeps measures, why a backend
  may decline) is a statement about a class of inputs, written in the docstring; examples are tests.

---

## 3. Design axes

Three independent questions are fused in today's classes:

1. **Meaning** — what the object denotes: a *signed function* `ℕ^k → ℝ` (any sign) or a *measure*
   (non-negative). For measures, a second, finer property: the *mass knowledge* — at most 1 (the input's mass
   is at most 1, statements never increase mass, and conditioning keeps it at most 1), finite (proven),
   infinite (by definition, e.g. second-order test functions), or unknown.
2. **Representation** — how the coefficients are held: closed form, product form, finite weight table,
   samples.
3. **Engine** — the arithmetic or computer algebra that computes on the expressions: SymPy, GiNaC, FLINT.
   (Today egcalc and `product_form` compute with Python `Fraction` dicts; decision 10 moves them onto FLINT.)

Today `SympyPGF` = (every meaning, closed form, SymPy), `GinacPGF` = (every meaning, closed form, GiNaC),
`GFCalculus` = (signed, product form, `Fraction` dicts), `RationalGF` = (signed, rational closed forms, FLINT),
`explicit` = (measure, weight table, `Fraction` or float).

Representation × engine, with the class that implements each combination:

| Representation \ engine | SymPy | GiNaC | FLINT |
|---|---|---|---|
| closed form | `SympyGF` (`--engine sympy`) | `GinacGF` (`--engine ginac`) | rational closed forms only: the kernel `RationalGF` (#417), one user today |
| product form | read from closed forms by `to_product_form` | – | `ProductFormGF` (v0.7.0, from egcalc) |
| finite weight table | – | – | – (`explicit` computes with `Fraction` or float; a planner only, decision 13) |

Long-term the product form runs on the engine the user chose (decision 10); then each column has a product
form.

**Decided.**

- **Meaning is a type** (`Measure` versus `GeneratingFunction`), not a property of a backend. The two types are
  related by composition: a measure *has* a generating function (decision 1). Meaning × backend is then
  additive (one measure class, one class per backend), not multiplicative.
- **Representation × engine is a backend**: one subclass of `GeneratingFunction` per combination, implementing
  hooks, as the engines do today. Shared case analysis stays in the abstract class.
- **Mass knowledge is a value** on the measure (`MassKnowledge`), not a class (decision 3): the operations that
  would have to move objects between such classes (a sum of two sub-probability measures is no longer one; Ψ)
  are exactly those the analysis uses most.
- **"Engine"** is the arithmetic or computer algebra that computes on expressions: SymPy, GiNaC, FLINT
  (decision 7). The user chooses the engine of the closed forms (`--engine sympy|ginac`); FLINT is not a user
  choice. The product form is not an engine but a representation that uses one: FLINT in v0.7.0, the user's
  engine later. **"Backend"** is the internal word for one representation on one engine, i.e. one
  implementation of `GeneratingFunction`. A strategy, not the user, chooses the representation in v0.7.0 (the
  linear program uses the product form); making it a user choice is v0.8.0.

---

## 4. The design, and the alternatives it was chosen from

### 4.0 One semantics, and the one place where the sign matters

Every statement `S` of the language denotes one linear map on coefficient functions,

    ⟦S⟧(f)(τ) = Σ_σ K_S(σ, τ) · f(σ),

with a non-negative kernel `K_S` given by the statement: an assignment moves the weight of `σ` to the updated
state, a guard keeps or drops it, a choice or a sampling statement splits it with probabilities, `observe` drops
the violating states (their weight goes to the violation mass). For every input state the kernel's weights add
up to at most 1. Applied to a measure, this map *is* the program's forward semantics; applied to a generating
function of any sign, it is the same map. The closed-form code computes this map on closed forms and the product
form computes it on product forms; there is no second semantics. Ψ (`occupation_time_step`) and Φ
(`second_order_step`) are built from these maps.

The sign matters in one place. Some statements send several states to one and therefore sum coefficients:
eliminating a variable, assignments that merge states (`x := 0`, `x := x % 2`, `x := y`), monus (`x := x - 1`
sends 0 and 1 to 0), sampling into a variable (its old value is summed out). Their sums have infinitely many
terms in general.

- On a non-negative `f` such a sum is always defined, possibly ∞. A measure therefore has an image under every
  statement; what can fail is only the representation, since a coefficient ∞ is not a generating function. The
  shared logic proves finiteness before it sums (mass knowledge, §4.7; today `_require_convergent_evaluation`),
  or the computation ends in "not implemented".
- On a signed `f` such a sum is defined only if it converges absolutely. That holds for every statement when
  `f ∈ ℓ¹`, and the image is again in `ℓ¹` (the kernel's weights per input state add up to at most 1). Without
  `ℓ¹` a summing statement has no meaning on `f`, although a closed-form computation of it (substituting
  `X = 1`) may still return a number: `1/(1 + X)` gives `1/2` at `X = 1`, while `1 − X + X² − …` has no sum
  there. Statements that only move or drop states (a shift, a guard) need no condition.

So signed functions carry a side condition, and whoever applies statements to them proves it. The #559 rule
proves `ℓ¹` (Theorem 14) before it computes Ψ, and Theorem 21 proves that the closed-form operations compute this
map on the loop-free bodies of its fragment. The linear program applies statements only to non-negative basis
functions (`b/D` with non-negative `b` and rates) and combines the images linearly; the templates of invariant
synthesis only propose candidates, which the rules then decide. Neither needs the side condition for soundness.
This is the only difference between the statement methods of the two types below.

### 4.1 Alternative A: inheritance per backend (the sketch)

```
«abstract» Measure                     «abstract» GeneratingFunction  (signed; shared case analysis,
      ▲                                      ▲                         obligation chains)
      │                                      ├── SympyGF ◀──────────────────────────┐
MeasureOps  (mixin: measure semantics,       ├── GinacGF ◀───────────────────────┐  │
  re-wrapping, mass knowledge)               └── ProductFormGF ◀──────────────┐  │  │
   ▲     ▲     ▲                                                              │  │  │
   │     │     └── ProductFormMeasure(MeasureOps, ProductFormGF) ─────────────┘  │  │
   │     └──────── GinacMeasure(MeasureOps, GinacGF) ────────────────────────────┘  │
   └────────────── SympyMeasure(MeasureOps, SympyGF) ───────────────────────────────┘

TableMeasure(Measure)   a finite table; implements Measure only
```

- **Semantics and case analysis.** The case analysis is a set of template methods of `GeneratingFunction`
  (today's `PGF` layers). The measure side is the mixin `MeasureOps`, which calls the generating-function
  methods through `super()` and re-wraps their results as `Self`. One place each — the constraint "defined
  once" holds.
- **Type safety: the `Self` problem.** Every public method of `SympyGF` is a method of `SympyMeasure`.
  - Methods that return `Self` in the generating-function class type a signed result as a measure:

    ```python
    class SympyGF(GeneratingFunction):
        def scale(self, factor: Weight) -> Self: ...       # natural for a signed function

    m: SympyMeasure = ...
    signed = m.scale(-1)       # mypy: SympyMeasure. Wrong, and silently so.
    ```

    So the generating-function class must return `GeneratingFunction` from every method that can leave the
    measures, and each measure class must override every statement method to return `Self` again. Any method
    added to the generating-function class later becomes a measure method without review.
  - Binary operators cannot be narrowed: `def __add__(self, other: Measure) -> Self` is an incompatible
    override of `def __add__(self, other: GeneratingFunction) -> GeneratingFunction` (parameters are
    contravariant). Each measure class needs `@overload`s, ordered from `Measure` to `GeneratingFunction`.
  - At run time, shared code that constructs results as `type(self)(…)` or through `self.factory()` (today:
    `from_expr` 11 times in `distribution`, and `SympyPGF(…)` in every hook) builds a `SympyMeasure` from a
    signed expression unless each construction site chooses the generating-function class. That error is silent.
- **From a function to a measure.** `SympyMeasure.of(f, proof)` copies the expression of a `SympyGF` into the
  measure class; a `ProductFormGF` needs `ProductFormMeasure.of`; conversions are per pair of classes.
- **Binary operations across representations.** Dispatch on the left operand's class; the right operand is
  converted, and `__radd__` must mirror it. Each measure class needs the conversions of its generating-function
  class plus the measure re-wrapping.
- **Migration cost.** Split `SympyPGF` and `GinacPGF` into two classes each, write the mixin, audit about 45
  inherited methods per measure class and every construction site in shared code; 35 files mention engine
  class names; the product form adds two classes.
- **What it gets right.** SymPy-specific code stays in a SymPy class; the measure side is written once;
  a measure can be passed wherever a generating function is expected without an accessor.

### 4.2 Alternative B: composition (decided, decision 1)

```
       «abstract» Measure                    «abstract» GeneratingFunction        (today's PGF)
       the statements: assign, restrict,     the same linear maps on coefficients (§4.0),
       split, eliminate, sample,             as shared case analysis
       assign_iid_sum, weighted, mix,
       +, zero
       non-negative; MassKnowledge;          any sign; signed arithmetic (-, scale, times);
       measure-only operations               verdicts on signs
       (scale ≥ 0, condition, normalized);   (filtering, updating, weighting, shapes);
       results; verdicts on measures         obligation chains (gf/rules)
              ▲                                ▲              ▲              ▲
              │                                │              │              │
          GFMeasure ───has a───────────▶   SympyGF        GinacGF      ProductFormGF
          base cases: families, zero,      closed form    closed form  product form on FLINT
          Dirac, test functions, input     on SymPy       on GiNaC     (shape hooks; later on
          check; step: the statements;                                  the user's engine)
          proof: of(function, Proven)
          (later: e.g. TableMeasure, a table of weights)
```

```python
# prodigy/distribution/measure.py
Weight = Union[int, Fraction, Expr]
"""A probability or factor: a number, or an expression of the language without program variables (constants and
parameters), parsed and type-checked."""

Result = Union[Expr, NotRepresentable]
"""A result: an expression of the language, or the explicit statement that the language cannot express it and
why (§4.11, §5.7)."""


class Measure(ABC):
    """A measure on the states: non-negative weights, mass finite or infinite, with parameters (non-negative for
    every admissible value of them). How the weights are held is not part of the interface; `generating_function` is
    a property of GFMeasure."""

    # the statements of the language: each method is one statement's linear map (§4.0). `GeneratingFunction` has them
    # under the same names, and GFMeasure applies them to its function; there is no shared type (§4.10).
    @property
    def variables(self) -> FrozenSet[str]: ...
    def assign(self, variable: str, value: Expr) -> Self: ...
    def restrict(self, guard: Expr) -> Self: ...                       # [G]μ
    def split(self, guard: Expr) -> Tuple[Self, Self]: ...            # ([G]μ, [¬G]μ)
    def eliminate(self, *variables: str) -> Self: ...                 # sum out
    def sample(self, variable: str, family: FunctionCallExpr) -> Self: ...
    def sample_from(self, variable: str, distribution: Self) -> Self: ...  # a computed distribution (PR 11b)
    def assign_iid_sum(self, variable: str, sampled: Expr, count: Union[VarExpr, NatLitExpr]) -> Self: ...
    def weighted(self, probability: Expr) -> Tuple[Self, Self]: ...   # (p·μ, (1 − p)·μ), p a probability (PR 9)
    def mix(self, weight: Weight, other: Self) -> Self: ...            # w·μ + (1 − w)·ν
    def __add__(self, other: Self) -> Self: ...
    def zero(self) -> Self: ...                                        # zero, on the same variables

    # the operations that only measures have
    @abstractmethod
    def scale(self, factor: Weight) -> Self: ...                       # factor ≥ 0; written c * μ, μ / c
    @abstractmethod
    def condition(self, violation: Measure) -> Self: ...               # μ / (1 − mass(violation))
    @abstractmethod
    def normalized(self) -> Self: ...                                  # μ / mass(μ)

    # verdicts
    @abstractmethod
    def has_finite_mass(self) -> Verdict[str]: ...                     # the value: mass() once proven (PR 10)
    @abstractmethod
    def is_less_or_equal(self, other: Measure) -> Verdict[NegativeCoefficient]: ...   # written μ <= ν
    @abstractmethod
    def is_equal(self, other: Measure, *, quick: bool = False) -> Verdict[Difference]: ...
    @abstractmethod
    def is_zero(self) -> Verdict[State]: ...

    # results
    @abstractmethod
    def mass(self) -> Result: ...
    @abstractmethod
    def mass_of(self, condition: Expr) -> Result: ...                  # μ({σ : σ ⊨ condition})
    @abstractmethod
    def integral(self, expression: Expr) -> Result: ...                # Σ_σ μ(σ)·expression(σ)
    # variance and covariance are no methods (decided in PR 8): derived queries in `analysis/moments.py`
    @abstractmethod
    def marginal(self, *variables: str) -> Self: ...
    @abstractmethod
    def finite_values(self, *variables: str) -> Optional[Self]: ...
    @abstractmethod
    def terms(self) -> Iterator[Tuple[Result, State]]: ...             # canonical order (#444)


@final
class GFMeasure(Measure):
    """A measure held as a generating function. Every instance is a measure by induction: it was created by
    definition or by the input check (the base cases), as the image of a measure under a statement (the step),
    or by a conversion that proved its function non-negative. The constructor checks nothing and is private to the
    module."""

    # base cases (zero() is one too)
    @classmethod
    def one(cls, factory: Type[CommonDistributionsFactory], *variables: str) -> GFMeasure: ...
    @classmethod
    def empty(cls, factory: Type[CommonDistributionsFactory], *variables: str) -> GFMeasure: ...
    @classmethod
    def diagonal(cls, factory, marks: Mapping[str, str], boolean=frozenset()) -> GFMeasure: ...  # test function
    @classmethod
    def from_input(cls, function: GeneratingFunction, text: str, variables: Sequence[str],
                   parameter_types: Mapping[str, Type]) -> Union[GFMeasure, Refuted[str], Undecided]: ...

    # conversions: they run the proof
    @classmethod
    def from_function(cls, function: GeneratingFunction, rule: Optional[PositivityRule] = None
                      ) -> Union[GFMeasure, Refuted[NegativeCoefficient], Undecided]:
        """``function`` as a measure, or why it is none."""
    @classmethod
    def from_difference(cls, larger: GeneratingFunction, smaller: GeneratingFunction
                        ) -> Union[GFMeasure, Refuted[NegativeCoefficient], Undecided]:
        """``larger - smaller``, if ``smaller`` is proven to lie below ``larger``."""
    @classmethod
    def from_checked_certificate(cls, function: GeneratingFunction, check: str) -> GFMeasure:
        """The named entry of ``linear-program-search``, whose exact checker works on another representation."""

    proof: Optional[Proven]                      # only on a measure that comes straight from a conversion
    unproven_reason: Optional[str]               # set by the escape as_unproven_measure (§4.10)
    mass_knowledge: MassKnowledge                # §4.7
    parameter_types: Mapping[str, Type]          # of the parameters in the proof of an input

    # the step: each statement maps measures to measures
    def _image(self, function: GeneratingFunction, *others: Measure) -> GFMeasure:
        """The image of this measure (and ``others``) under a statement. Private: only the statement methods of
        this class call it, and each says why its statement keeps measures (a non-negative kernel, §4.0)."""


class GeneratingFunction(ABC):                   # today's PGF, renamed in v0.7.0 (decision 2)
    """A function ℕ^k → ℝ (coefficients of any sign), held in one representation on one engine."""
    def __sub__(self, other: GeneratingFunction) -> GeneratingFunction: ...         # f - g
    def __neg__(self) -> GeneratingFunction: ...                                    # -f
    def scale(self, factor: Weight) -> Self: ...                                     # any sign; c * f, f / c
    def times(self, other: GeneratingFunction) -> GeneratingFunction: ...           # f * g
    def is_non_negative(self, rule: Optional[PositivityRule] = None) -> Verdict[NegativeCoefficient]: ...
    def is_less_or_equal(self, other: GeneratingFunction) -> Verdict[NegativeCoefficient]: ...  # f <= g
    def is_equal(self, other: GeneratingFunction, *, quick: bool = False) -> Verdict[Difference]: ...
    def is_zero(self) -> Verdict[State]: ...
    def is_literally_zero(self) -> bool: ...
    def has_finite_support(self) -> bool: ...
    def value_at_one(self) -> Result: ...      # the coefficient sum, where the series converges absolutely at 1
    def to_expression(self) -> Result: ...     # the closed form as an expression of the language
    # v0.8.0 (#559):
    def is_absolutely_summable(self) -> Verdict[UnitPolydiscZero]: ...  # in ℓ¹
```

- **Semantics and case analysis.** The meaning of each statement is written once, as the contract of the method of
  `Measure` (the docstring gives the operation on coefficients, §4.0). The case analysis that computes it
  is the shared logic of `GeneratingFunction` (today's `PGFFiltering`, `PGFUpdating`, plus `weighting.py` from
  the counter operators and the shape normalisation of §4.6). `GFMeasure` applies the same code to its function.
  The handlers call the methods of `Measure` only (§4.10).
- **Type safety.** No implementation is shared between `Measure` and `GeneratingFunction`, so each declares its
  own return types: the statement methods return `Self` on both (correct on both); the signed operations exist
  only on `GeneratingFunction`. A measure in general has nothing to do with a generating function, so `Measure` has no
  property for one; only `GFMeasure` has it, and never `None`. Code that works on the formula of a measure writes
  `function_of(μ, "the operation")`, the one place that asks for the representation; it ends with "not implemented" if
  the measure is held in another way (PR 11c). A signed difference of two measures is then
  `function_of(μ, …) - function_of(ν, …)`: visible and typed as a generating function. The proof rules need none: they
  ask `is_less_or_equal`, `remainder` (what is left of μ without ν, a measure if ν ⪯ μ), `mass_difference` and
  `has_mass_at_most`, and the representation decides how to answer.
  `typing.Self` in protocols needs Python 3.11, the oldest version the CI runs.
- **How an object becomes a measure: by induction**, all in `measure.py`.
  - *Base cases by definition:* `one` (every variable is 0), `empty`, and `diagonal`, the second-order test
    functions. The families need no case: a draw is a statement (`sample`), whose arguments are checked.
  - *Base case by the input check:* `GFMeasure.from_input` runs `check_input_expression` (a finite measure).
    `analysis.input_distribution.proven_input(function, program)` calls it with the program's variables and the
    types of its parameters, which the measure remembers.
  - *Step:* every statement maps measures to measures, because its kernel is non-negative (§4.0). The statement
    methods of `GFMeasure` apply the function's method and keep the image as a measure through the private
    `_image`. The step is not a way for some function to become a measure; it is the reason why images of
    measures stay measures.
  - *Conversion:* any other function becomes a measure only through `from_function` or `from_difference`, which run
    the proof themselves and return the measure, or `Refuted` with the negative coefficient, or `Undecided`. (The
    first version of this design took a function and a proof separately; then a proof about another function could be
    passed.) This is the `I ⪰ 0` of `upper_bound_by_superinvariant`, a fixed point
    certified by the pair of rules (§6.2), the upper bound `U`, and in v0.8.0 the exit part of an `ℓ¹` fixed
    point, non-negative by Theorem 16 (the rule's `Proven` cites the theorem and the obligations it proved).

  Python cannot make proofs unforgeable; an allowlist test (`tests/test_measure_construction.py`) lists the modules
  that may call the constructor, the named entry of `linear-program-search`, `with_finite_mass` and the escape, so a
  new call site needs review.
- **Binary operations across representations.** `GeneratingFunction.__add__` and the other binary operations
  require both operands on one backend and otherwise convert in a fixed direction: product form → closed form
  always (exact, through SymPy objects, not text), closed form → product form only where `to_product_form`
  succeeds; a mixed operation converts to the closed form on the session's engine, so the result does not depend
  on the operand order. SymPy × GiNaC is an error (one engine per session, as today). Measures inherit this
  through their functions.
- **Migration cost.** One new module (`measure.py`, about 30 short delegating methods, each with a one-line
  justification), the protocol, `ProgramState` made generic, handler and rule signatures; the backend classes
  keep their code. §7 cuts it into PRs.

### 4.3 Alternative C: generic composition, `GFMeasure[R]`

Composition with a type parameter for the backend: `GFMeasure[ProductFormGF]` and `GFMeasure[SympyGF]` cannot be
added without a conversion, statically. The engine is chosen at run time, so the analysis would be typed
`Measure[GeneratingFunction]` almost everywhere, and the parameter would thread through `ProgramState`,
`Frame`, every handler and rule. The only gain — mixing representations — is rare (the linear program inside one
backend; the conversion rule above covers the rest). Not now; the run-time check of alternative B is enough.

### 4.4 Alternative D: one class with a brand or a flag

Keep one class and mark measures by `NewType("Measure", PGF)` or by a field. `NewType` makes `Measure` a
subtype of the generating function — the coupling the maintainer excluded — gives no run-time guard, and has
no place for measures that are not generating functions. A flag is checked only at run time and every method
must branch on it; `known_convergent_series` is such a flag today. Rejected.

### 4.5 Comparison and decision

| | A: inheritance per backend | B: composition | C: generic B | D: brand or flag |
|---|---|---|---|---|
| `Measure` and `GeneratingFunction` coupled by inheritance | not the interfaces; each concrete measure is a generating function | no | no | yes (subtype) / one class |
| a signed result typed as a measure | possible (inherited `Self`) | not possible | not possible | brand: no measure-returning operations at all |
| run-time guard | each construction site | the constructors of `measure.py` | the constructors of `measure.py` | none / per method |
| classes per new backend | 2 | 1 | 1 | 1 |
| measures held in another way than as a generating function | yes | yes | yes | no |
| statements on generating functions (templates, #559) | generating-function methods; handlers typed twice | one protocol, handlers once | same | same |
| migration | split engine classes, audit inherited methods | wrapper, generic handlers | B + generics everywhere | small |

**Decided: B (decision 1).** It satisfies the constraints of the brief without relying on review to catch
inherited signed methods: what is a measure is decided by the induction of §4.2, and the statements are one
protocol for both kinds. It keeps the core of the sketch (SymPy code in a SymPy class; the measure side free of
SymPy) and costs one delegating class instead of a second class per backend.

### 4.6 The backend contract and the egcalc cut (decisions 8, 9, 10, 17, 22)

**Why today's assignment path does not fit the product form: `x := x + 1`.** `update` finds no literal value
(`_literal_value`), so `_evaluate` hands `x + 1` to `_evaluate_binop` (`pgf/updating.py:159–193`), which works
through two fresh variables `xl` and `xr`:

1. `_evaluate(x, xl)` calls `_update_var(xl, "x")`, which copies `x` into `xl`: on SymPy it substitutes
   `XL := 1` and then `X → X·XL`, so `f(X)` becomes `f(X·XL)`;
2. the literal `1` needs no variable (`xr` stays unused);
3. `_update_sum("x", "xl", "1")` sets `x := xl + 1`: it sums out the old `x` (`X := 1`), then substitutes
   `XL → XL·X` and multiplies by `X`, giving `X·f(X·XL)`;
4. `_marginal(xl, xr)` sums out the temporaries (`XL := 1`): the result is `X·f(X)`.

For `f = P(X) / (1 − r·X^p)` the intermediate `f(X·XL)` has the denominator `1 − r·X^p·XL^p`, a factor in two
variables. The product form allows only factors in one variable each, so the intermediate is not in product
form, although the result `X·P(X) / (1 − r·X^p)` is. (Each step also builds a new closed form, and on SymPy each
construction cancels: #569.) egcalc avoids this by matching the shape of the statement first. The contract
therefore gets two tiers:

1. **Shape hooks**, called by shared code after it has put the statement into a normal form (with
   `linear_form`, which egcalc already uses): `assign_constant(x, c)`, `shift(x, k)`, `monus_constant(x, k)`,
   `copy_affine(x, a, y, b)` (`x ≠ y`), `add_linear(x, {y: a})`, `restrict_relation(x, rel, c)` (today
   `_filter_relation`), `restrict_residue(x, m, r)` (today `_arithmetic_progression`), `eliminate(vars)` (today
   `_marginal`), `times_polynomial(p)`, `sample_family(x, family, args)`. The normal form of each statement is
   computed once per AST node and cached.
   - The closed forms inherit defaults written with today's hooks, in today's order, so their output stays
     byte-identical: `shift(x, 1)` on SymPy runs exactly the four steps above. A direct closed-form `shift`
     (`f ↦ X·f`, no temporaries, no cancellation) is a separate, measured change in the direction of #569 and
     #570.
   - The product form implements every shape natively — `shift(x, 1)` multiplies the numerator by `X` and keeps
     `D` — and declines where its class ends.
2. **Computer-algebra hooks** (today's) for the general cases: the closed forms implement them; the product form
   declines those that would leave the product form.

A hook that cannot compute returns `Declined(reason)` instead of `None`, so the shared code can say why: it
raises "not implemented" naming the program's construct (`spelled(…)`) and the reason ("sampling
x := geometric(2/3) needs the factor 1 − 1/3·x, but the denominator's factor for x is 1 − 1/2·x"). Fragment
membership is checked before a run with `language.fragments.check(TEMPLATE_CALCULUS, …)`, as `problem.py` does
today; conditions that depend on `D` are found during the run and end the same way.

**The denominator `D` (decision 9).** `D` has one factor `1 − rᵢ·Xᵢ^pᵢ` per variable (rate 0: no factor), as
egcalc's `Denominator` holds it. It is composed of

- the factors of the **input distribution** of the loop: the input must be in product form
  (`to_product_form`); if it is not, the product form does not apply, as today (`problem_from_loop` raises
  `UnsupportedProgram`);
- the factors of the **synthesis template**, chosen by the planner (`parameters.py`);
- the factors that **sampling statements** introduce: `x := geometric(1/3)` multiplies by
  `(1/3) / (1 − 2/3·X)`, so `D` needs the factor `1 − 2/3·X` for `x`.

The input's factors and those of the sampling statements are forced (today `forced_rates`); the planner chooses
the rest. Two different forced factors for one variable, or a statement that needs a factor outside `D`, end in
"not implemented" naming the construct. The candidate generator (the planner) composes `D`; the backend
holds it and declines what needs another factor.

**Geometric sampling inside the loop body (decision 22).** Today the planner forces the factors of geometric
sampling before the loop and rejects it inside the body (`problem.py`: "geometric sampling is only supported
before the loop"), although egcalc's `_assign_sample` already computes it. The product-form PR lifts the
restriction for the following class, with this justification in the docstring of `sample_family`:

- *The class:* a statement `x := geometric(q)` with a rational `q`, `0 < q < 1`, applied to `f = P / D` whose
  denominator has the factor `1 − (1−q)·X` (period 1) for `x`, that is, `D = (1 − (1−q)·X)·D'` with `D'` free
  of `X`. (`q = 1` is the point mass at 0, a finite family.)
- *Why the image stays over `D`:* sampling sums out `x` and multiplies by the generating function
  `q / (1 − (1−q)·X)` of the distribution. Summing out `x` is defined for every polynomial `P`, signed or not
  (the residuals of the template are signed), because the coefficients decay like `(1−q)ⁿ` along `x`; it gives
  `P|_{X=1} / (q·D')`, where `P|_{X=1}` is `P` with `X` set to 1. Multiplying by `q / (1 − (1−q)·X)` gives
  `P|_{X=1} / D`: the image is in product form over the same `D`, with a numerator free of `X`; no division, no
  new factor, no cancellation. egcalc's `_assign_sample` computes the same today.
- *Outside the class:* if `D`'s factor for `x` has another rate or a period above 1, the backend declines with
  the reason, naming the factor the statement needs and the factor `D` has. The planner forces the factor
  `1 − (1−q)·X` for every variable that the body samples geometrically, as it does today for the statements
  before the loop; two different forced factors for one variable (from the input, the statements before the
  loop or the body) end in "not implemented" naming the statement.
- *Tests on generic members:* random rational `q`, random numerators over random sets of variables, and loops
  with random guards whose bodies sample a variable from `geometric(q)`, compared with the closed forms on SymPy
  and GiNaC by the differential tests; and the declines, for a factor with another rate and for one with
  period 2.
- *Results:* such loops were `unknown` for the product form and can now get bounds. This is the one place where
  v0.7.0 may change results; §7.1 says how the product-form PR proves that it changes nothing else.

**Closure of the product form** (stated for the class, in the hooks' docstrings): with `D` a product of
one-variable factors,

- `+`, `-`, `scale` by a rational: closed (the union of the factors is again such a product);
- `times`: closed for a polynomial or a function in disjoint variables, otherwise declined;
- `shift`, `assign_constant`, `monus_constant`, `restrict_relation` with one variable: closed;
- `restrict_residue(x, m, r)`: closed if `m` divides the period of `x`'s factor or `x` has none;
- `copy_affine` and `add_linear`: closed if every source variable has finite support (no factor);
- `eliminate(x)`: closed if the rate of `x`'s factor is below 1, otherwise the sum diverges;
- `sample_family`: finite families always; `geometric(q)` if `D`'s factor for the variable is `1 − (1−q)·X`
  (the class above); other families, parameters and `assign_iid_sum`: declined;
- fresh variables: the dimension grows with a rate-0 factor.

**Leaving the product form in the middle of a run** ends with "not implemented" naming the construct (v0.7.0).
Continuing the run on the closed form is v0.8.0.

**The engine of the product form (decision 10).** The numerator is a polynomial in FLINT's `fmpq_mpoly`; `D` is
the list of factors. egcalc's own `Fraction` dicts go. The kernel `RationalGF` is not used: it reduces every
result by a GCD, and the product form must never cancel or simplify (decision 17). Long-term the polynomial
arithmetic of the product form runs on the engine the user chose.

**The linear program and the certificates through the interface.** The template `H = Σⱼ hⱼ·bⱼ/D` is a
product-form generating function whose numerator has the unknown coefficients `hⱼ` as additional ring variables,
each coefficient linear in them. Its residual is `Ψ(H) − H = g + T(H) − H` with `T(H) = ⟦B⟧([G]H)`, and `T` is
linear (§4.0), so one run of the body through the generic handlers gives `T(H) = Σⱼ hⱼ·T(bⱼ/D)`, and the
coefficient of `hⱼ` in the residual, `T(bⱼ/D) − bⱼ/D`, is the column of basis element `j` in the linear program.
The product form keeps the unknowns linear: it declines `times` of two functions with unknowns and a factor that
contains one. The linear program reads `D · residual`, a polynomial for the fragment (checked, not assumed). A
certificate is a candidate: the linear program is a candidate generator (`LinearProgramSearch`, §6.4), and
`upper_bound_by_superinvariant` and `lower_bound_by_finite_subinvariant` decide it with the same obligations as
any other candidate, on the product form. `verify_certificate` and `GFCalculus.run` go away. There is no
re-check on SymPy or GiNaC at run time (decision 10); the differential tests compare the backends on random
members of the fragment. Running the same linear program on `SympyGF` or `GinacGF` needs only a hook
`_numerator_over(D)` (or a decline) on the closed forms: that is the measurement planned in `architecture.md`
(T14, step 3), whether a closed-form engine can replace the product form after #569–#571.

**Speed (decision 17).** The goal is today's speed; the alarm is at twice today's time, measured on the 88
programs of `loop-rules.md` §7 with `linear-program-search` (today `evt_sandwich`): the time to build the
residuals, `TemplateLP.time_build`, plus the time to decide the certificates, on both engines. Required from the
start:

1. the product form never cancels or simplifies;
2. no text round trips: FLINT objects and AST nodes throughout;
3. the normal form (shape) of each statement is computed once per AST node and cached;
4. the run is silent: a silent scope of the session (`Scope(silent=True)`), no messages, no steps;
5. one pass for all unknowns, as above. egcalc does not do this today: it runs the body once per basis
   numerator (`synthesis.py:155–162`), so the generic path pays its per-statement overhead (checks, frames)
   once instead of once per unknown.

Above twice today's time, a profiler finds the cause and the fix goes into the generic path; there is no
special path for the linear program.

### 4.7 Mass knowledge (decision 3)

`GFMeasure` carries `MassKnowledge ∈ {AT_MOST_ONE, FINITE, INFINITE, UNKNOWN}`. The semantics propagates it:
`restrict`, `assign`, `eliminate`, `sample`, `weighted` keep it; `mix` keeps `AT_MOST_ONE`; joining the two parts
of a `split` keeps it; a general `+` turns `AT_MOST_ONE` into `FINITE` (sums of occupation times); the
second-order test functions are `INFINITE`; measures created from a proof are `UNKNOWN` until `has_finite_mass`
is proven. Evaluating at 1 (marginals, masses, moments) is allowed for `AT_MOST_ONE` and `FINITE` (Abel's theorem
for non-negative series with finite mass) and otherwise needs today's proof (`_is_proven_finite_measure`).

In v0.7.0 the field mirrors today's flags and the context variable stays the source of truth, so nothing
changes. In v0.8.0 the context variable goes and each object knows its own mass.

**As implemented (PR 11c):** two states, `FINITE` and `UNKNOWN`. Statements keep `FINITE`, a binary operation needs it
on both sides, and a conversion gives `UNKNOWN`. Inside an analysis the context variable decides as before; outside one,
a measure of known finite mass is evaluated at 1 without a new proof.

### 4.8 Verdicts (decisions 4 and 20)

**For a reader who expects an `Optional[bool]`.** A check in Prodigy has three outcomes, not two. *Proven*
means a proof was found. *Refuted* means the opposite was proven, and then there is always a witness a reader
can check: a state with a negative coefficient, a state where two measures differ, a zero of a denominator.
*Undecided* means neither, and it comes with a reason: which rule gave up, which construct is not implemented.
An `Optional[bool]` with `None` for "undecided" looks equivalent but is dangerous. `None` is falsy, so
`if not a.decide_equal(b):` treats "undecided" as "refuted" without any visible mistake; there is no place for the
witness or the reason; and nothing makes the caller handle the third case. In a tool whose results are exact, a
proven bound, or unknown, reading "undecided" as "no" (or as "yes") is a soundness bug.

**The classes.** Three frozen dataclasses with a common private base that has no truth value:

```python
class _Verdict:
    def __bool__(self) -> NoReturn:
        raise TypeError("a verdict is three-valued: use .proven, .refuted, .undecided or match")


@final
@dataclass(frozen=True)
class Proven(_Verdict):
    reason: str
    about: Optional[Claim] = None        # the property and the object it was proven of (GFMeasure.of checks it)
    proven: ClassVar[bool] = True
    refuted: ClassVar[bool] = False
    undecided: ClassVar[bool] = False


@final
@dataclass(frozen=True)
class Refuted(_Verdict, Generic[W]):
    reason: str
    witness: W                           # required by the type
    proven: ClassVar[bool] = False
    refuted: ClassVar[bool] = True
    undecided: ClassVar[bool] = False


@final
@dataclass(frozen=True)
class Undecided(_Verdict):
    reason: str
    proven: ClassVar[bool] = False
    refuted: ClassVar[bool] = False
    undecided: ClassVar[bool] = True


Verdict = Union[Proven, Refuted[W], Undecided]
```

Reading a verdict:

```python
match image <= candidate:                # Ψ(I) ⪯ I? (`<=` is is_less_or_equal, §4.9)
    case Proven():
        ...                              # use the candidate
    case Refuted(witness=state):
        ...                              # report the state where the inequality fails
    case Undecided(reason=why):
        ...                              # keep the candidate open and say why
```

or, where only a proof counts, the short form `if (image <= candidate).proven:`. A final `case _:` with
`assert_never(verdict)` lets mypy check that every outcome is handled. `if verdict:`, `not verdict` and
`verdict and other` raise `TypeError` at the first test run; mypy's `strict_equality = True` flags
`verdict is True` and `verdict == True` as comparisons of non-overlapping types (today `mypy.ini` does not set
it). The witness types say what refutes: `NegativeCoefficient` for signs and order, `Difference` for equality,
`State` (a non-zero coefficient) for zero, `str` for mass as today, `UnitPolydiscZero` for `ℓ¹` (one variable
only, Proposition 23).

Migration (decision 20): the verdict PR replaces the class methods `Verdict.proven(…)`, `Verdict.refuted(…)` and
`Verdict.undecided(…)` by the constructors `Proven(…)`, `Refuted(…)` and `Undecided(…)`. The old methods cannot
stay as deprecated names, because `proven` is now an attribute of every verdict: external callers get an
`AttributeError`, and the release notes name the replacements. `.value` was a deprecated property (True,
False or None) until PR 5 removed it (no deprecation period, §7.1), and `Verdict` stays importable from `prodigy.distribution` as the union type.

### 4.9 Operators (decisions 5 and 21)

Named methods are the API; the operators are shorthand for them, as operator overloading is in C++. No operand
is text.

| Written | Means | On measures | On generating functions |
|---|---|---|---|
| `a + b` | `add` | measure + measure → measure | function + function → function |
| `c * a`, `a * c`, `a / c` (`c` a number or a weight expression) | `scale(c)`, `scale(1/c)` | `c ≥ 0`, otherwise `ValueError` | any `c` |
| `f * g` | `times` | – (`TypeError`) | the product of the functions |
| `f - g`, `-f` | subtraction, negation | – (`TypeError`; use `split`) | yes |
| `w*f + (1-w)*g` | the same measure as `f.mix(w, g)` | yes | yes |
| `a <= b`, `b >= a` | `a.is_less_or_equal(b)` | `Verdict[NegativeCoefficient]` | the same |
| `a < b`, `b > a` | `a <= b` and not equal: proven if both parts are proven; refuted if `a <= b` is refuted or equality is proven | `Verdict` | the same |
| `a == b`, `a != b` | structural equality: same backend, variables and parameters, identical canonical expression | `bool` | `bool` |
| semantic equality | `a.is_equal(b)` | `Verdict[Difference]` | the same |
| equality seen at once | `a.is_equal(b, quick=True)` | `Verdict[Difference]`, proven or undecided | the same |

- **Order is a verdict.** Measures are only partially ordered, so `a <= b` returns the three-valued verdict
  (§4.8). A sort or a `min`/`max` over measures calls `bool()` on a verdict and raises `TypeError`: such code
  was a bug before and now fails loudly. No code in `prodigy/` does it today (§1.3); the verdict PR repeats the
  search over the tests and relies on the `TypeError` for the rest.
- **`==` is structural.** It returns `bool`, never raises, and agrees with a new `__hash__`, so measures and
  generating functions work as dict keys, in sets and with `in`. Today `==` is "true only with a proof"
  (cancellation on SymPy, structural comparison on GiNaC); its callers that mean semantic equality (for example
  `cli/proofs.py`) move to `is_equal(…)`. The verdict PR finds them with a grep and with one local test run in
  which `__eq__` between two distributions raises.
- **The cheap form of equality.** `is_equal(b, quick=True)` asks only for what is seen at once (`engine_only` until PR
  11c, which spoke of the representation). For generating functions this is the engine's own comparison (the hook
  `_provably_equal`: cancellation on SymPy, the canonical form on GiNaC; the `==` of every engine before v0.7.0),
  so it is proven or undecided, never refuted, and runs no SymPy fallback. It is the same question with less
  effort, not a second name for it, for checks inside iterations where "not shown equal" only means "go on": the
  fixed-point stop of the Kleene iteration. The complete `is_equal` there cost a SymPy cancellation in every step
  and made the unrolling on GiNaC several times slower (a regression of #575, fixed in its follow-up).
- **Scaling a measure (decision 21).** The factor must be non-negative; a negative number raises `ValueError`. A
  factor with parameters is allowed under the admissibility convention of the soundness requirement (§2): it
  stands for a value that is non-negative for every admissible parameter value, that is, for every value that
  makes the program's probabilities lie in [0, 1]. Such factors come from probabilities of the program and from
  conditioning, whose checks stay where they are (`checked_probability`; the positivity check of the valid mass
  is part of `condition` since PR 8).
- **`mix` and the operator form.** `w*f + (1-w)*g` is the same measure, but the general `+` keeps only "finite"
  where `mix` keeps "mass at most 1" (§4.7), so the handlers call `mix`. For a weight that is an expression of
  the language, `1 - w` must be built as an expression; `f.mix(w, g)` is shorter.
- **Text operands** (`dist * "0"`, `dist / str(valid)`) were removed in PR 8 (decision 33, no deprecation
  period): the operands are a distribution of the same engine or a weight (`int`, `Fraction` or an expression in
  the parameters, `Weight`); text and floats give Python's `TypeError`. A distribution is not divided by a
  function: that is `condition`.

### 4.10 Measures only: the handlers, the rules and the one exception (decisions 14 and 15)

**A formula may propose or be refuted; only a measure proves.** The instruction handlers, the queries, the loop
strategies' rules and `ProgramState` take and return `Measure`. `handle_if`:

```python
# before #572 (prodigy/analysis/instructionhandler/ite_handler.py)
def handle(frame: Frame, instruction: IfInstr, state: ProgramState) -> ProgramState:
    sat_part = state.dist.filter(instruction.cond)
    non_sat_part = state.dist - sat_part                 # a signed subtraction on a measure
    zero = state.error * "0"                             # a text operand
    if_branch = frame.run(instruction.true, ProgramState(sat_part, zero))
    else_branch = frame.run(instruction.false, ProgramState(non_sat_part, zero))
    return ProgramState(if_branch.dist + else_branch.dist, state.error + if_branch.error + else_branch.error)


# after
class ProgramState(NamedTuple):
    dist: Measure
    error: Measure

def handle(frame: Frame, instruction: IfInstr, state: ProgramState) -> ProgramState:
    """``if (c) {A} else {B}``: A runs on the part that satisfies c, B on the rest, and the results add up."""
    satisfied, violated = state.dist.split(instruction.cond)
    zero = state.error.zero()
    if_branch = frame.run(instruction.true, ProgramState(satisfied, zero))
    else_branch = frame.run(instruction.false, ProgramState(violated, zero))
    return ProgramState(if_branch.dist + else_branch.dist, state.error + if_branch.error + else_branch.error)
```

`split` returns two measures (justified once, in `GFMeasure.split`), and mypy refuses a generating function for a
state. The first version of this decision had handlers for both types, against a protocol `Transformable`. Most of the
code could not use the freedom (a loop, a query and a `dist` value are defined on measures only), and the type did not
say what the result of a run on a formula is worth.

**One run of the body** (`rules/operators.py`). `occupation_time_step(frame, loop, g, I) -> OccupationStep` runs the
body once on ⟨I⟩_G and returns what belongs together: the `image` Ψ(I) = g + ⟦body⟧(⟨I⟩_G), the `violation` mass V(I)
that the run loses to an `observe`, and the guarantee `body` with which the body was analysed. A rule takes a proven
measure and calls it itself; nobody hands a rule a step or an equation.

**The one exception** (`invariants/exact/candidate.py`). A template with unknown coefficients is no measure, and a
candidate may have a sign that is not decided. `step_of_candidate(frame, loop, g, f) -> CandidateStep` is the only
function in which a generating function goes through a loop body. Inside, it wraps the function with the escape
`as_unproven_measure(f, reason)`; its result is a generating function again, so mypy refuses it for a rule.
- It *proposes*: a solution of f = Ψ(f) for the unknowns is a candidate, which the rules check.
- It *refutes*, if the body was analysed exactly. The computation reads only the formula of f. Either f is no measure, and
  then it is not the occupation times of the loop, or it is one, and then this was a run on a measure and f ≠ Ψ(f).
- It never proves. A guarantee needs the run of a rule on a measure.

#635 tracks whether this exception shows a missing concept (a template is a family of formulas).

**The measure first** (decision 15; `fixed_point.bounds_of_fixed_point`). A candidate without parameters to solve is
converted to a measure, which decides `I ⪰ 0`. With a measure, the body runs once, on the measure, and this run proves or
refutes the equation. Without one, the formula goes through `step_of_candidate`, which may still refute it. The
generators check the instances of their templates in the same way and hand the outcome on (`Candidate.bounds`), so
neither the sign nor the body is analysed twice. A second run per candidate would double with every level of nested
loops: with given invariants, seven nested loops took 20 times as long with it.

### 4.11 Results as expressions of the language (decisions 6, 18 and 19)

Results — masses, probabilities, expected values, variances, coefficients, the closed form of a measure — are
expressions of the language (`prodigy.language` AST), not strings (`prodigy.distribution.result`). A separate
value type exists only where the language cannot express a result: `NotRepresentable(construct)`, returned in
place of an expression (`Result = Union[Expr, NotRepresentable]`) and printed as
`not representable in the language: <construct>`, with no fallback text; the union makes every caller that
needs an expression handle the case (mypy checks it). §5.7 lists what results can contain and, for each gap,
whether it was added to the language (decision 18) or is reported as not representable.

- **Conversion.** Each engine converts its own form with its hook `to_expression` (SymPy walks its expression,
  GiNaC the expression tree of the bindings, `prodigy_ginac.expression_tree`); `from_expression` takes an
  expression back into the engine (as operand, e.g. a mass as the weight of `scale`), without SymPy
  and without the canonical form. Results are real-valued and use the ordinary `-` (not monus). Exact results
  never contain floats: a float inside an exact result is `not representable: float` and a bug.
- **Printing (decision 19, revised 9.12.).** Every result is printed in `.ppy` syntax, identically on both
  engines: the engine that computed it brings it into its canonical form (`canonical()`: one fraction, expanded
  numerator and denominator, common factors cancelled), converts it with `to_expression`, the CAS-free normal
  form of `prodigy.language.normal_form` fixes the order of terms, the numbers and the signs (also the sign of
  sum factors, which GiNaC chooses by the creation order of its symbols), and the `.ppy` and LaTeX printers write
  it. There is no separate display simplification (the option "Simplify the shown result" and
  `prodigy.distribution.display` are removed). The canonical form runs only when printing (final output; the
  step trace prints the distribution as computed), with a time limit and bounds on size and degree; beyond them
  the normal form of the result as computed is printed. `prodigy.distribution.printing` holds this pipeline and
  no SymPy: the shared path has none.
- **Inside the analysis.** Code that compares or adds results (`upper_track.normalized`, the residuals of the
  session, the intervals of the queries, the witness search) works on expressions: sums and differences in the
  normal form, numbers through `constant_value`, comparisons exactly for rationals and otherwise by interval
  arithmetic (`prodigy.language.numeric.compare`, undecided if the intervals overlap), never by parsing text.
  `∞` is evaluated in the extended reals (`∞ - ∞` is undefined, not 0). The loop rules still compute in SymPy;
  their values enter the output through the engine's reader of engine text (`result_of_text`).
- **Approximations.** A float appears only where an approximation is asked for (the `…_float` fields, the
  decay estimate of the linear program) and is marked as such.

---

## 5. Method and hook inventory

Columns: **new home** — `M` `Measure`, `G` `GeneratingFunction` (today `PGF`), `T` both (the statements),
`H` backend hook, `L` `prodigy.language`, `–` removed after the deprecation period. **Product form** — `computes`,
`declines` (ends in "not implemented" naming the construct), or `via shapes` (needs the shape tier of §4.6).
Callers are those of §1.3. Old names were planned as deprecated wrappers until v0.8.0; decided instead: renamed
names are removed without forwarding (§7.1).

### 5.1 Arithmetic and comparison (the four forms become one verdict per question)

| Today | New home | New name and type | Product form |
|---|---|---|---|
| `__add__(Operand)` | T | `+`: measure + measure → measure; function + function → function (§4.9) | computes (union of factors) |
| `__sub__(Operand)` | G | `-` on generating functions only; measures use `split` | computes |
| `__mul__(Operand)` (`dist * "0"`, `* str(p)`) | M / G | a number times a measure or function → `scale`; `dist * "0"` → `zero()`; a choice → `mix`; function times function → `times` | rational factor: computes; parameter: declines; `times`: a polynomial or disjoint variables, otherwise declines |
| `__truediv__(Operand)` | M / G | `/ c` → `scale(1/c)`; conditioning → `condition(violation)`; `normalized()` | computes (rational) |
| `__eq__` (true only with a proof) | T | `==` structural, `bool`, with `__hash__`; semantic equality is `is_equal` | computes |
| `decide_equal → Optional[bool]` | M, G | `is_equal(other) → Verdict[Difference]` | computes (complete: common denominator) |
| `==` in early exits of iterations (the fixed-point stop) | M, G | `is_equal(other, quick=True)`: the engine's own comparison, proven or undecided (§4.9) | computes |
| `decide_le_verdict → NonnegVerdict` | M, G | `is_less_or_equal(other) → Verdict[NegativeCoefficient]`, written `a <= b` or `b >= a` | computes (complete) |
| `decide_le → Optional[bool]`, `__le__` (raises when undecided), `_decided` | – | `a <= b` returns the verdict | – |
| `decide_lt`, `__lt__` (raises when undecided) | M, G | `a < b` (and `b > a`) returns a verdict: `<=` and not equal | computes |
| `decide_nonneg(rule)` | G | `is_non_negative(rule=None) → Verdict[NegativeCoefficient]` | computes (complete; `first_negative` is the witness) |
| `decide_finite_mass() → MassVerdict` | M | `has_finite_mass() → Verdict[str]` (PR 10: `MassVerdict` removed; the value is `mass()` once proven); the precondition "non-negativity proven" is now the type | computes (complete: rates below 1) |
| (new, v0.8.0, #559) | G | `is_absolutely_summable() → Verdict[UnitPolydiscZero]` (in `ℓ¹`) | computes (complete in lowest terms: every rate of absolute value below 1) |
| `is_provably_zero` | T | `is_zero() → Verdict[State]` | computes |
| `is_zero_dist` | T | `is_literally_zero() → bool` (today's meaning; merging it into `is_zero` changes results, v0.8.0) | computes |
| `is_finite` (finite support) | T | `has_finite_support() → bool` (decided: a polynomial after cancellation) | computes |
| `has_non_finite_value` | G | `has_infinite_value() → bool` | computes (never) |
| `declare_finite_measure()` | M | removed; the knowledge is a value of the measure, `with_finite_mass()` (§4.7) | – |
| `Verdict.proven(…)`, `.refuted(…)`, `.undecided(…)`; `.value` | – | `Proven(…)`, `Refuted(…)`, `Undecided(…)`; `.proven`, `.refuted`, `.undecided`, `match` (§4.8) | – |

### 5.2 Results and queries

| Today | New home | New name and type | Product form |
|---|---|---|---|
| `get_probability_mass() → str` | M | `mass() → Result` | computes |
| (on generating functions, signed) | G | `value_at_one() → Result` | computes |
| `get_probability_of(cond) → str` | M | `mass_of(condition) → Result` | computes for the guards `restrict` can do |
| `get_expected_value_of(expr) → str` | M | `integral(expression) → Result` | first moments of variables: computes; other expressions: declines |
| (from `query_handler`) | – | decided in PR 8: no methods; `variance(dist, e, label)` and `covariance(dist, a, b, label)` in `analysis/moments.py`, composed of `integral` and `mass` (a formula in expected values, shared later by `Var[d]` in nested inference) | – |
| `__str__` (the engine's text) | T | unchanged, for logs and messages; results use `to_expression() → Result` | computes |
| `query_marginal` | M, private | `_query_marginal` | – |
| `normalize()` | M | `normalized()` | computes |
| `get_state() → (State, str)` | M | `some_state() → Tuple[State, Result]` | computes |
| `__iter__` | T | `terms()` (values as `Result`); `__iter__` kept | computes |
| `approximate(threshold)` | M | `partial_sums(threshold)` (no caller outside `distribution`) | computes |
| `approximate_unilaterally` | M, private | `_partial_sums_in(variable, mass)` | computes |
| `native_coefficients` | H | `_native_coefficients` (GiNaC) | – |
| `copy(deep)` | T | `copy()`; deprecated where objects are immutable | computes |

### 5.3 Names

| Today | New home | New name | Product form |
|---|---|---|---|
| `get_variables` | T | `variables` (property, `FrozenSet[str]`) | computes |
| `get_parameters` | T | `parameters` | computes (always empty; the unknowns of a template are not parameters) |
| `get_symbols` | T | `symbols` | computes |
| `get_fresh_variable(exclude)` | T | `fresh_variable(avoid)` | computes (a rate-0 factor) |
| `set_variables(*v)` | T | `with_variables(*v)` | computes (rate-0 factors) |
| `set_parameters(*p)` | T | `with_parameters(*p)` | declines (parameters) |

### 5.4 Statements

| Today | New home | New name | Product form |
|---|---|---|---|
| `filter(cond)` | T | `restrict(guard)`; `split(guard)` for if and observe | computes: comparisons affine in one variable, `x % m = r` where `m` divides the period, `not`/`and`/`or`; declines: guards in several variables, parameters, non-affine |
| `filter_state(state)` | T | `restrict_to(valuation)` | computes |
| `without_computed_terms` | G, private | `_without_computed_terms` | monus by a constant: computes; `//`: declines |
| `update(BinopExpr(EQ, x, e), approximate)` | T | `assign(variable, value, approximate=None)` | via shapes: the shapes of §4.6 compute, the rest (`*`, `/`, `%`, `**`, `//` with variables) declines |
| `update_iid(sampled, count, variable)` | T | `assign_iid_sum(variable, sampled, count)` | declines |
| (from `sample_handler`) | T | `sample(variable, family)` | finite families compute; `geometric(q)` if `D`'s factor for the variable is `1 − (1−q)·X`, also inside the loop body (decision 22); others decline |
| (from `counter_operators`, `state_dependent`) | T | `weighted(probability)` → the pair `(p·f, (1 − p)·f)` (state-dependent probabilities, PR 9) | finite support: computes; otherwise declines |
| (from `probchoice_handler`) | T | `mix(weight, other)` | computes (rational weight) |
| (from `analyzer.condition_distribution`) | M | `condition(violation)` | computes |
| `marginal(*v, method=INCLUDE/EXCLUDE)` | T | `marginal(*v)` (keep) and `eliminate(*v)` (sum out) | computes if the summed-out rates are below 1 |
| `checked_marginal(*v, proof)` | M | `finite_marginal(*v)` (raises `NonFiniteMarginalError` unless a finite measure) | computes |
| `finite_support(*v)` | M | `finite_values(*v) → Optional[Self]` | computes |
| `hadamard_product(other)` | G | `coefficientwise_product(other)` (no caller) | declines |
| `evaluate(expression, state)`, `evaluate_condition(cond, state)` | L | `value_in(expression, state)`, `holds_in(condition, state)` (functions on expressions and states, in `prodigy.language.evaluation`) | – |
| `factory()` | – | the closed-form backend of the session's engine (`ForwardAnalysisConfig`), or the backend of `measure.generating_function` | – |
| `_engine_text` | H | unchanged | computes |

### 5.5 Factories (`CommonDistributionsFactory`)

| Today | New home | New name | Product form |
|---|---|---|---|
| `geometric`, `uniform`, `bernoulli`, `binomial` | backend + M | `SympyGF.geometric(…)` etc. → a generating function; a measure draws with `sample(variable, call)` | finite families compute; `geometric(q)` if `D`'s factor for the variable is `1 − (1−q)·X` |
| `poisson`, `log`, `negative_binomial` | backend + M | as above | declines |
| `zero`, `one` | M, G | `zero()`; `GFMeasure.one(factory, *variables)`, `GFMeasure.empty(factory, *variables)` | computes |
| `from_expr(text, *vars)` | backend + M | `backend.parse(text, *variables) → G` (the allowlist first; the variables as separate arguments, like `one` and `from_expression`); `GFMeasure.from_input(function, text, variables, parameter_types)` (with the finite-measure proof) | rational closed forms with a product denominator (`to_product_form`); otherwise declines |

### 5.6 Hooks

| Today (`PGFHooks`) | Tier | New name | Product form |
|---|---|---|---|
| `_series_expression` | computer algebra | unchanged | computes |
| `_probability_mass` | computer algebra | `_value_at_one` | computes (rates below 1) |
| `_normalize` | computer algebra | unchanged | computes |
| `_sympy_expression`, `_from_sympy_expression` | computer algebra | unchanged | computes / rational with a product denominator, otherwise declines |
| `_exhaustive_search` | computer algebra | unchanged | computes |
| `_filter_relation(var, EQ/LEQ, bound)` | shape | `_restrict_relation` | computes |
| `_arithmetic_progression(var, m)` | shape | `_restrict_residue` | computes if `m` divides the period; otherwise declines |
| `_find_symbols`, `_with_names` | computer algebra | unchanged | computes |
| `_update_var(temp, var)` (copy into a temporary) | computer algebra | unchanged; the shapes `assign_constant`, `copy_affine` above it | via shapes: declines when `var` has a factor |
| `_update_sum(temp, a, b)` | computer algebra | unchanged; the shapes `shift`, `add_linear` above it | via shapes |
| `_update_scaled(temp, var, factor)` | computer algebra | unchanged | computes if `var` has no factor |
| `_termwise(op, temp, l, r)` | computer algebra | unchanged | computes (finite) |
| `_update_subtraction` | computer algebra | unchanged; the shape `monus_constant` above it | via shapes |
| `_compose_iid` | computer algebra | unchanged | declines |
| `_marginal(vars, method)` | shape | `_eliminate`, `_keep` | computes (rates below 1) |
| (new) `_assign_constant`, `_shift`, `_monus_constant`, `_copy_affine`, `_add_linear`, `_times_polynomial`, `_sample_family` | shape | defaults from the computer-algebra hooks (closed forms) | computes, with the closure conditions of §4.6 |
| (new) `_numerator_over(D)` | computer algebra | for the linear program on any backend | computes (the numerator) |
| SymPy only: `_arithmetic`, `_coefficient_sum`, `settings`, `configured`; `GeneratingFunctionSettings` | – | stay in the SymPy backend; the settings class becomes `SympySettings` in the rename PR | – |
| GiNaC only: `_sympy_function` (re-parses the engine's text), `from_dist`, `_PrefixCoefficients` | – | stay in the GiNaC backend; once the rules call the verdicts on the objects (the rules PR), the SymPy form can be computed once per object, the fix of #571 | – |
| `_subtraction_never_negative` | computer algebra | unchanged | computes |

The private helpers of the `PGF` layers (`_filter_*`, `_binary_by_cases`, `_by_constant`, `_update_monus`,
`_update_floor_division`, `_split_over_finite_supports`, `_require_*`, `_convergence_obstacle`,
`_is_proven_finite_measure`, `_series_expected_value`, …) are the shared case analysis and stay in
`GeneratingFunction`; the shape-hook PR puts the normal form of statements in front of them, and
`_declared_context` becomes the mass-knowledge check of §4.7.

### 5.7 Results: what the language cannot express yet (decisions 6 and 18)

Sources: the code paths below, and the value fields (`closed_form`, `mass`, `prob`, `value`, `bound`, `upper`,
`lower`, `residual_mass`, `error_probability`, …) of about 11,400 stored outputs of six earlier golden runs in
the worktrees (both engines, both sides). In those outputs the values contain only numbers, names, the four
arithmetic operations, powers, `exp` (about 35,000 values), `log` (about 1,900) and `nan` (366 watch values
of the step trace). Everything else below comes from the code.

| A result can contain | Where it comes from | Expressible in the language today | Decided (decision 18) |
|---|---|---|---|
| numbers, names of variables and parameters, `+ − * /`, integer powers | every closed form, mass and coefficient | yes (`NatLitExpr`, `RealLitExpr`, `VarExpr`, `UnopExpr`, `BinopExpr`) | – |
| `exp(…)`, `log(…)` | the Poisson and logarithmic families, integrals of `1/(1 − x)` in the counter operators, sums of such series | only as a call of an unknown function: `FunctionCallExpr` accepts any name, and the type checker knows the distribution families | added: the elementary functions of the allowlist's `MATH_FUNCTIONS` — `exp`, `log`, `sqrt`, `sin`, `cos`, `tan` — as real functions of the expression language |
| `sqrt(…)`, `cos`/`sin` of rational multiples of π, the constants `pi` and `I` | roots of unity in the multisection of `x % m = r` (`roots_of_unity.py:77`: `cos(angle) + I·sin(angle)`); `sympy.solve` in invariant synthesis | `sqrt`, `cos`, `sin` with the functions above; `pi` and `I` no (a name `pi` reads as a variable) | added: `pi` as a named real constant. No imaginary unit (the language has no complex numbers): a closed form with complex roots of unity is `NotRepresentable` (`not representable in the language: complex number`) |
| ∞ (`oo`, `-oo`) | infinite expectations and second moments (`query_handler.py:171–177`), masses of occupation times | yes: `RealLitExpr.infinity()` | expressible; the rule of `result.py` stays: a distribution, mass or error probability containing ∞ is no result (`NonFiniteResult`), an expectation ∞ is reported with its guarantee |
| undefined values: `nan`, `zoo`, `AccumBounds`, an unevaluated `Limit` | an expectation under mass 0, a division by zero, a limit SymPy could not take (`has_non_finite_value`) | no | not representable, by design: `NotRepresentable`; today's reporting stays (error `NonFiniteResult`; a query value gets `bound` `unknown` and a warning, #316) |
| `Min(…)`, `Max(…)` | the residual of `lower_bound_by_finite_subinvariant` when parameters stay symbolic (today `lower_induction.py:94`: `sympy.Min(residual, gap)`) | no | added: `min` and `max` as functions of the expression language |
| `CRootOf`, `Piecewise`, special functions (`polylog`, `LambertW`, `gamma`, `zeta`, `hyper`, `lerchphi`; GiNaC's `Li2`, `psi`, `tgamma`), unevaluated `Sum`, `Integral`, `Derivative`, `Subs` | `sympy.solve` of degree five or more; SymPy's summation and integration with parameters; GiNaC's functions | no | not representable: `NotRepresentable` naming the construct (`polylog`, `Piecewise`, …); none occurs in the stored outputs |

Adding constants and functions to the language means the parser, the printers and the type checker know them
(as real-valued); a program that uses them is accepted, and the analysis may still answer "not implemented"
for it, as for any construct it cannot compute. `pi` is resolved like a name: where a program declares a
variable or parameter `pi`, the declaration wins, so no program changes its meaning; a result that contains the
constant π is then `not representable in the language: pi (the program declares a name pi)`.

As carried out by PR 7b: each engine names the construct it cannot write (`complex number`, `nan`,
`complex infinity`, `float`, the name of a special function or of a SymPy class such as `Piecewise`, an
unreadable name); a float in an exact result is a bug. The golden run of the PR counts the constructs that
occur; its PR proposes as open decisions which of them the language should get.

Real values written with complex roots of unity (decided in PR 7b, option A): before a value becomes a result,
the shared logic (`result.in_real_form`) asks the engine's hook for its real form, for operands and for printing
alike. SymPy writes the real part with `expand_complex` (variables and parameters real) and accepts it only if
`simplify` turns the imaginary part into a literal 0; GiNaC uses `real_form` of `prodigy-ginac-bindings`. If the
imaginary part is not shown to vanish, the value stays `not representable in the language: complex number`;
there is no second path with the engine's native value. A negative number to a non-integer power is the
engines' principal value, a complex number, never a real power of the language.

---

## 6. Glossary (decided in the naming round)

The naming round with the maintainer decided the names below (decisions 23 to 29, §8.1), and decision 30 settled the
names proposed after it. Each strategy also gets a short form for the command line (decisions 31 and 32, with the
table); decision 34 hyphenates the names and makes the commands single words. Old names fail (decided: no deprecation
period, §7.1).

### 6.1 Naming rules

The first naming PR writes these rules into `architecture.md` and `CLAUDE.md`.

- **Rules** are named `<result>_by_<property of the candidate>`. A rule only checks a given candidate and
  concludes; it does not know where the candidate came from.
- **Candidate generators** (the role `CandidateGenerator`, today `Source`) are named after *how* they search.
  What they produce is given by the candidate's type.
- **Strategies** (the class `LoopStrategy`, today `Preset`; today's registration class `LoopStrategy`, with its
  texts, merges into it) are named after their concrete method. Their **group** in the CLI and the GUI is the
  abstract level: the result that is guaranteed if the strategy succeeds.
- Names must be understandable to developers who code but are not experts in programming languages or
  verification. Mathematical names (Kleene, Park, Kozen) appear only in docstrings, as references.
- **Occupation time** replaces "EVT" and "expected visiting times" everywhere: code, CLI, GUI, docs and
  messages. The occupation time of a state is the expected number of times the loop head is reached in it.

### 6.2 Rules

| Today | Name | What the rule checks and concludes |
|---|---|---|
| `kleene` (`rules/kleene.py`) | `lower_bound_by_iteration` | Iterating the loop, or Ψ, from zero: every iterate is below the least fixed point, so its exit part is a lower bound. |
| `lower_induction` | `lower_bound_by_finite_subinvariant` | A non-negative `ν` with finite mass and `ν ⪯ Ψ(ν)` gives the lower bound `[¬G]ν`, which misses at most the smaller of `mass(Ψ(ν)) − mass(ν)` and `mass(g) − mass([¬G]ν)`. Finite mass is part of the property. |
| `park` | `upper_bound_by_superinvariant` | A non-negative `I` with `Ψ(I) ⪯ I` is above the least fixed point, so `[¬G]I` is an upper bound on the loop's output (with the series identity of #276). |
| `park_program` | `upper_bound_by_second_order_superinvariant` | The same for a second-order superinvariant `I`, a function from measures to measures (today written as a loop-free program), with `Φ(I) ⪯ I`: decided by the second-order check as `Φ(I) ≡ I` and refuted only with a witness. |
| `exact_fixed_point` | none: dissolved | A fixed point `I = Ψ(I)` is a superinvariant and, with finite mass, a finite subinvariant. The strategy applies `upper_bound_by_superinvariant` and `lower_bound_by_finite_subinvariant` to the same candidate and puts both bounds into the result that exists today: the lower side and the proven upper side (`LoopOutcome`, `Guarantee.upper`, `UpperTrack`), and `Interval(lower, upper)` for queries. Equal bounds are exact. With an over-approximated body, or a mass that is infinite or undecided, only the upper bound remains, as today (§7.3). There is no combinator class. |

Each rule lives in a module of its name in `analysis/loops/rules/` (`lower_bound_by_iteration.py`,
`lower_bound_by_finite_subinvariant.py`, `upper_bound_by_superinvariant.py`, which also holds the second-order
variant, as `park.py` does today; decision 30). `kleene.py`, `park.py`, `lower_induction.py` and
`exact_fixed_point.py` are gone (PR 4 forwarded them, PR 5 removed the forwarding), and helpers named after a rule (`kleene_guarantee`, …)
follow its new name.

### 6.3 Operators and building blocks

| Today | Name | One sentence |
|---|---|---|
| Ψ, `evt_operator` | `occupation_time_step` | One step of the occupation times at the loop head, `H ↦ g + ⟦B⟧([G]H)` ("step" as in a simulation step); its least fixed point is the measure of occupation times, whose exit part is the loop's output. |
| Φ, `transformer`, `cav_phi` | `second_order_step` | From a second-order candidate `I`, today written as a loop-free program, it builds `if (G) { B; I } else { skip }`: one unfolding of the loop with `I` as its rest (Kozen in the docstring). The analysis's wrapper `transformer` goes; `cav_phi` in `prodigy.language.operations` takes the name. |
| `loop_step` | `step_where_guard_holds` | Takes the states for which the loop guard holds, runs the body once and splits the result into the part where the guard still holds and the part that exits; the step of `lower_bound_by_iteration`. Its docstring states the relation to `occupation_time_step`: `n` applications of it from 0 are the sum of the first `n` states this step produces, `Ψⁿ(0) = s₀ + … + sₙ₋₁` with `s₀ = g` and `sₖ₊₁ = ⟦B⟧([G]sₖ)`, both parts of the step on `sₖ`. |
| `exit_part` | keep | `[¬G]f`, the part that leaves the loop. |
| `VisitingTimes`, `KleeneState` (`rules/kleene.py`) | `OccupationTimes`, `IterationState` | The state of `lower_bound_by_iteration` when it iterates Ψ, and the protocol of its states. |
| Obligation labels (`equal(I, Ψ(I))`, `leq(Ψ(I), I)`, `leq(nu, Phi(nu))`, `nonneg(I)`, `finite_mass(I)`, …) | written out: `equal(I, occupation_time_step(I))`, `less_or_equal(occupation_time_step(I), I)`, `non_negative(I)`, `finite_mass(I)`, … | The labels in certificates and messages, which today write Ψ also as `Phi` (Appendix A); the rename map of the first naming PR lists them all (§7.3). |
| Obligations (`nonneg`, `finite_mass`, `leq`, `equal`, `in_l1`) | the interface verdicts | `is_non_negative`, `has_finite_mass` (decision 3), `is_less_or_equal`, `is_equal` (decision 5), `is_absolutely_summable` (v0.8.0). |
| `Verdict` | keep, with `Proven`, `Refuted`, `Undecided` | The outcome of a check: proven, refuted with a witness, or undecided with a reason; never a truth value (decision 4). |

**As implemented (the first naming PR, #572 PR 4).**
- Every rule returns `RuleOutcome(guarantee, verdicts, values)` (`rules/common.py`). `verdicts` is an ordered dict
  from the premise label to its `Verdict` (`Proven`, `Refuted` with its witness, `Undecided`, each with its reason);
  `values` holds what a strategy needs for the certificate and the result. `RuleOutcome.if_proven(verdicts,
  offered, values)` is the one constructor: the offered guarantee if every premise is proven, else
  `Guarantee(UNKNOWN)`; `failed` and `reason` name the first premise that is not proven. `Evidence`, `Obligation`,
  `RuleResult`, `body_allows`, `_SOUND_BODIES`, `upper_bound` and `kleene_guarantee` are gone (`ImportError` with
  the replacement).
- **The body premise** is an ordinary verdict `body` inside each rule (`body_premise(scope_kind, sound)`), with the
  justification in the rule's docstring: `lower_bound_by_iteration` allows an exactly analysed or
  under-approximated body, `upper_bound_by_superinvariant` and the second-order variant an exactly analysed or
  over-approximated one, `lower_bound_by_finite_subinvariant` only an exactly analysed one (Appendix A, 10).
- `is_occupation_time_fixed_point(frame, loop, g, I) -> Verdict` (`rules/operators.py`) decides `I = Ψ(I)`
  everywhere (the check of a given candidate, the synthesis). Since the PR on decision 14 it is
  `bounds_of_fixed_point(…).equation` (§7.1, "Measures only").
- The pair on a fixed point is `invariants/exact/fixed_point.py` (`bounds_of_fixed_point`): the premises it shares
  are decided once (`SharedPremises`), the guarantee and the message of every row of the former table are kept
  (`tests/analysis/test_fixed_point_pair.py`). `upper_bound_by_superinvariant` checks the convergence of the exit
  part for a formal loop body (#393, Appendix A, 11).
- Not renamed here (the second naming PR): `evt_invariant_check`, `synthesize_evt_invariants`,
  `evt_subinvariant_verification`, `_evt_certificate` and everything on the level of strategies and generators.

### 6.4 Roles and candidate generators

| Today | Name | One sentence |
|---|---|---|
| `Source` | `CandidateGenerator` | Proposes candidates for a loop and proves nothing: a `Protocol` "iterable over `Candidate`". |
| `Preset`, `Presentation`, and the registration class `LoopStrategy` | `LoopStrategy` | A strategy: a generator, the rules it applies, a stopping policy and a presentation (the fields `generator`, `rule`, `stop`, `during`, `outcome`), together with its name, group, parameters and texts. `StrategyTexts` stays: the five texts a user reads, grouped. |
| `Candidate` | keep | An unproven candidate for a rule, `value: Union[str, Program, GeneratingFunction]`. |
| Candidate kinds `INVARIANT`, `SUBINVARIANT`, `PROGRAM` | an `Enum`: `SUPERINVARIANT = "superinvariant"`, `FINITE_SUBINVARIANT = "finite_subinvariant"`, `SECOND_ORDER_SUPERINVARIANT = "second_order_superinvariant"` | The property the rule checks, so that the candidate's type says what a generator produces. A second-order superinvariant is a function from measures to measures; a program is one notation for it, and another calculus with another syntax may come later. |
| The template source of `evt_synthesis` (`exact/strategies.templates`) | `RationalFunctionEnumeration` | Enumerates rational-function templates up to a degree and solves for their parameters. |
| The linear program with egcalc of `evt_sandwich` | `LinearProgramSearch` | Searches eventually geometric templates by linear programming on the product form; created by rule PR 3b. |
| `user` | `UserInput` | The candidate the user gives as the strategy's parameter. |
| `ai.LanguageModel` | `LanguageModelQuery` | Asks a language model attempt by attempt and tells it why a candidate was rejected. |
| `exploration.extrapolation` | `RationalFunctionFit` | Fits a rational function to the iterates of the occupation times; used by the exploration mode. |

Generators are iterables (decided after PR 4): each generator class is built per loop from the task and the
stopping policy (`UserInput(task, stop, …)`, `RationalFunctionEnumeration(task, stop)`, …) and yields
`Candidate`s from `__iter__` with `yield`. There is no `__next__`, so a generator can be iterated again and is
never silently empty on a second pass. The functions that PR 4 left get no method names of their own:
`evt_invariant_check` becomes `UserInput.__iter__` (the parameter solving a private helper),
`synthesize_evt_invariants` becomes `RationalFunctionEnumeration.__iter__`, `evt_subinvariant_verification`
becomes `check_finite_occupation_subinvariant` (after its strategy) and `_evt_certificate`
becomes `_occupation_invariant_certificate`; the old public names in `prodigy.analysis.tools` are removed, no
forwarding (decided: no deprecation period, §7.1). The old form `LoopStrategy(run=…)` is removed in
v0.7.0 without a deprecation path (decided: clean up now, not at the next milestone); the release notes say so.

### 6.5 Strategies and their groups (CLI and GUI)

The group of a strategy is the result that is guaranteed if it succeeds: **Upper bound**, **Lower bound**,
**Two-sided bound**, and **Exact**, a two-sided bound whose interval is a point (keys `upper_bound`,
`lower_bound`, `two_sided_bound`, `exact`; `other` stays for strategies of extensions). "Exact" stays empty for
now: no strategy guarantees exactness. The invariant strategies are in "Upper bound" and become exact only with
proven finite mass, which their texts say. Empty groups are not listed, as today. `auto` stands without a group.

| Today | Name | Group |
|---|---|---|
| `auto` | `auto` | none |
| `invariant` | `check-program-equivalence` | Upper bound (equal to the loop only if the loop terminates almost surely) |
| `evt_invariant` | `check-occupation-invariant` | Upper bound |
| `evt_synthesis` | `rational-function-enumeration` | Upper bound |
| `ai_invariant` with the form `evt_invariant` | `ask-language-model-for-superinvariant` | Upper bound |
| `ai_invariant` with the form `evt_subinvariant` | `ask-language-model-for-subinvariant` | Lower bound |
| `unroll` and `mass_threshold` | `iterate`: at most N iterations; the option `threshold` stops earlier once that mass is captured | Lower bound |
| `evt_subinvariant` | `check-finite-occupation-subinvariant` | Lower bound |
| `evt_sandwich` | `linear-program-search` | Two-sided bound |
| `evt_iterate` | not a strategy: the exploration mode `explore-occupation-times`, which helps to guess an invariant and is listed apart from the strategies in the CLI and the GUI | – |

In v0.7.0 the language-model strategy for superinvariants checks the equality `I = Ψ(I)`, as today: a fixed
point is a superinvariant. Its prompts say "occupation times" only (no "expected", no explanation in parentheses). Accepting real superinvariants `Ψ(I) ⪯ I` is a v0.8.0 capability (decision 28, §7.4).
Splitting `ai_invariant` and merging `unroll` with `mass_threshold` change parameters; §7.3 shows how old
decisions keep working.

On the command line every strategy and the exploration mode also has an official short form (`--loop 0=lps`),
accepted wherever the long name is; the GUI, the docs and the JSON output use the long names (decisions 31 and 32,
with the table). The names are hyphenated, and the commands are single words without short forms (decision 34).

### 6.6 Other terms

| Term | One sentence | Name |
|---|---|---|
| Occupation times (today "expected visiting times", EVT) | The expected numbers of visits of the loop head per state; their measure is the least fixed point of Ψ. | "occupation time" everywhere (decision 23) |
| `explicit` | The semantics on finite weight tables, used to explore a loop numerically and to plan template parameters. | module `weight_tables`, type `WeightTable` (decision 13) |
| `ClosedForm` (obligations) | The SymPy expression of an object, which the proof chains read. | removed by the rules PR (PR 10): the chains take the objects and read them privately |
| Mass knowledge, `known_convergent_series` | What is known about the mass of a measure; today a context variable meaning "these objects are finite measures". | `MassKnowledge` (decision 3), per object in v0.8.0; until then the context variable, documented with that meaning |
| `verify_certificate` | The exact check of a certificate of the linear program: non-negativity, sub- or superinvariance, mass. | goes: a certificate is a candidate for the two rules (rule PR 3b) |
| egcalc, `GFCalculus` | The exact calculus on product forms of the linear program. | the backend `ProductFormGF` in `gf/product_form/` (decision 11) |
| PGF | Today's base class of the engines; holds signed functions and occupation times too. | `GeneratingFunction` (decision 2) |
| Distribution | Today's interface; covers all six kinds of §1.2. | `Measure` (non-negative); signed objects are `GeneratingFunction`s; `Distribution` deprecated in v0.7.0, removed in v0.8.0 |
| Engine | The arithmetic or computer algebra that computes on expressions: SymPy, GiNaC, FLINT. | keep (decision 7) |
| Representation | How the coefficients are held: closed form, product form, finite weight table, samples. | keep |
| Backend | One representation on one engine: one implementation of `GeneratingFunction` (`SympyGF`, `GinacGF`, `ProductFormGF`). | keep (decision 7) |
| `D`, product form | The denominator `∏ᵢ (1 − rᵢ·Xᵢ^pᵢ)` of a template; functions `P/D` have eventually geometric coefficients. | keep |
| Series identity (#276) | Whether a fixed point of the closed form is one of the series semantics: every step must be an operation on formal power series. | keep |
| Scope kind, the body premise | The guarantee with which the loop body was analysed, and which rules stay sound with it. | keep; `body_allows` became the premise `body` of each rule (§6.3, as implemented) |
| Monus | Subtraction on naturals, truncated at 0. | keep |

---

## 7. Migration plan

### 7.1 v0.7.0: fifteen PRs, types first

Each PR branches from an up-to-date `main` after the previous one it depends on is merged (no stacked PRs),
keeps lint at 10.00/10 and mypy clean, runs `make test-fast`, `make fuzz` and the tests of the change, and proves
unchanged results with `make golden` (both engines, byte for byte, in the background; the default run, which
skips the cases near the limit) before it is merged. A PR that changes engines, proof rules or loop strategies,
or may change results or timing, runs `make golden FULL=1` (every case), the product-form PR (13) among them. There are two kinds of exception, and their rows say how they prove what they change: the
two naming PRs change names in the output and nothing else, so golden compares after applying their rename map
(§7.3); the product-form PR (decision 22) may strengthen results and nothing else. Every rename states its
leftover search (code, tests, docs, messages, frontend, vendored bundles).

**No deprecation period** (decided: v0.7.0 ships without deprecated aliases or forwarding for the renames; this
replaces the plan below, in which old names stayed as deprecated wrappers or aliases that delegate and warn until
v0.8.0). An old name, command, option or module path simply fails with the usual error (`ImportError`,
`AttributeError`, an unknown strategy or command); the release notes list old → new in one table. PRs 3 to 5 had
added forwarding; PR 5 removed it with its own. The rows below say "removed, no forwarding" where they planned
aliases. The `.pgcl` format (#432, #433) and the `Distribution` interface (PR 11, PR 15) are not renames and keep
their own plans.

| Order | PR | Content | Proof beyond golden |
|---|---|---|---|
| 1 | **Verdicts and comparisons** | the classes `Proven`, `Refuted`, `Undecided` (§4.8), `__bool__` raises, `strict_equality = True`; the class methods `Verdict.proven(…)`, `.refuted(…)`, `.undecided(…)` replaced by the constructors (decision 20: external callers get an `AttributeError`, the release notes name the replacements), the 57 constructions and the `.value is …` tests moved, `.value` removed (no forwarding; it was a deprecated property until PR 5); the three-valued names on today's interface (`is_equal`, `is_less_or_equal`, `is_non_negative`, `has_finite_mass`, `is_zero`, `is_literally_zero`, `has_finite_support`), the old ones removed, no forwarding (deprecated until PR 5); `<=`, `<`, `>=`, `>` return verdicts; `==` structural with `__hash__`, its semantic callers moved to `is_equal`; the search for sorts and `min`/`max` over measures (§4.9) | each old name is gone (`AttributeError`); tests that `if verdict:` and a sort over measures raise `TypeError` and that `Verdict.proven` raises `AttributeError` |
| 2 | **Removal of the alias `GeneratingFunction`** | delete `GeneratingFunction = SympyPGF` and the re-export module `prodigy/distribution/generating_function.py` (due at the end of v0.7.0 anyway); the six test files (with `tests/conftest.py`) switch to `SympyPGF`; the SymPy engine's module answers the old name with an `ImportError` that names the replacement; `architecture.md` | a test that the old imports fail with that message |
| 3 | **Rename to `GeneratingFunction` and `gf/`** | `PGF` → `GeneratingFunction`, `SympyPGF` → `SympyGF`, `GinacPGF` → `GinacGF`, `GeneratingFunctionSettings` → `SympySettings`; the package `prodigy/distribution/pgf/` → `gf/`; removed, no forwarding: the forwarding package, the old class names and the #511 re-export modules (added here, removed in PR 5; §7.2) | old imports fail; the layering and module-layout tests on the new paths; golden is unaffected (class and module names occur only in tracebacks, which golden masks) |
| 4 | **Loop names I: rules and operators** | the rules and their modules (`lower_bound_by_iteration`, `lower_bound_by_finite_subinvariant`, `upper_bound_by_superinvariant`, `upper_bound_by_second_order_superinvariant`), the operators (`occupation_time_step`, `second_order_step`, `step_where_guard_holds`), `OccupationTimes`, `IterationState`, the rule constants and the obligation labels, written out (§6.2, §6.3); the exact fixed point dissolved into the pair of rules; the upper rule takes over the check of #393, and the lower rule's entry in `_SOUND_BODIES` allows only an exactly analysed body (Appendix A); "occupation time" in the identifiers, messages and docstrings of `analysis/loops`, the mathematicians' names only as references in docstrings; forwarding modules and deprecated names for the old ones; the naming rules in `architecture.md` and `CLAUDE.md` (decisions 23 to 26 and 30); removed, no forwarding: the old modules, names and `exact_fixed_point` (added here as deprecated, removed in PR 5) | golden after the rename map (§7.3); a test per row of today's guarantee table of the exact fixed point; each old name fails |
| 5 | **Loop names II: strategies and groups, no aliases** | the strategies, groups, texts and parameters of §6.5 (`iterate` with `threshold` and `iterations=unlimited`, the two language-model strategies with prompts that say "occupation times", the exploration mode `explore-occupation-times`); `CandidateGenerator` (a protocol) and the merged `LoopStrategy` (`Preset`, `Presentation` and `Source` flattened into it, `StrategyTexts` kept, `run=` removed), the candidate kinds as an `Enum`, the generators `RationalFunctionEnumeration`, `UserInput`, `LanguageModelQuery` and `RationalFunctionFit` as iterables built per loop, the leftovers of PR 4 renamed once (§6.4); removed, no forwarding: the old strategy names, CLI commands and Python names, and the forwarding of PRs 3 and 4 (decided, see above); the CLI commands, `prodigy loop_strategies` and the interactive menu numbered by group; the GUI (labels, groups, `GUI_DEFAULTS`; a saved setup with an unknown strategy uses the default and says so); the catalog, `benchmarks/golden_cases.py` and the docs (decisions 27, 28 and 30) | golden after the rename map; old names fail with the normal error (an unknown strategy lists the known ones, an unknown command or option, `ImportError`/`AttributeError`); a frontend test that a saved setup with an old name restores and is reported |
| 6 | **Command names, hyphenated strategy names, short forms and completion** | the commands of decision 34 (one word each, `heuristics` for the three listings, `--heuristic` and its companions on the commands that may run the synthesis, `linear_program_search` and `check_finite_occupation_subinvariant` removed in favour of `analyze --loop`); the hyphenated strategy, exploration-mode and parameter names of decision 34 everywhere a user sees them; the short forms of decisions 31 and 32 (the rule, its three strategy exceptions and the table) in the registry of strategies, resolved wherever a strategy name is resolved (`--loop`, `--decisions`, the GUI's requests), after the long names, with no alias step (there are no aliases); a strategy whose name or short form clashes is refused; `prodigy strategies` (text and JSON) shows them; Click's shell completion documented in `cli.rst` and the README, with the strategy names completed after `--loop ID=`; loop records, JSON, certificates, the GUI, the docs and the catalog keep the long names | golden after the rename map `benchmarks/renames/572-pr6.json` (with `572-pr6-cases.json` for the case sets); a test that names and short forms are disjoint and that every short form follows the rule or is one of the listed exceptions; a test per short form that it runs like its long name; completion tests with Click's `ShellComplete`; the old command, option, strategy and parameter names fail |
| 7 | **Results as expressions of the language**, in two PRs (decided): 7a the language, 7b the results | 7a: the additions to the language of decision 18 (`exp`, `log`, `sqrt`, `sin`, `cos`, `tan`, `min`, `max`, the constant `pi`) in the parser, the printers and the type checker, and "not implemented" in the analysis for programs that use them; 7b (revised 9.12.): `to_expression` and `from_expression` per engine (GiNaC through the expression trees of the bindings, no SymPy); `NotRepresentable`; `mass`, `mass_of`, `integral`, `value_at_one`, `to_expression`, `terms`, `some_state` return `Result`; the `get_*` methods are removed; every result is printed in `.ppy` syntax from the AST: the engine's `canonical()`, `to_expression`, the CAS-free normal form, the printer, identical on both engines (§4.11); the display simplification is removed; `upper_track.normalized` and the residuals of the session work on expressions | golden `FULL=1` with every difference checked for the same value and the print time per case; `(1-x)/(4-4x+x^2)` prints the same on both engines; a test per gap of §5.7; a program that declares a variable `pi` gets `not representable` for π |
| 8 | **Handlers I: statements and queries through the interface** | `split`, `mix`, `scale`, `condition`, `sample`, `zero` in the shared logic; the operators as shorthand (§4.9); text operands removed (decision 33); variance and covariance as derived queries in `analysis/moments.py` (decided in PR 8); the handlers of if, observe, choice, sampling and queries, and `analyzer.condition_distribution`, call only interface methods; SymPy leaves these handlers | the moved tests keep their messages |
| 9 | **Handlers II: state-dependent probabilities** | `counter_operators.py` and the case split of `state_dependent.py` move into the shared logic (`gf/weighting.py`), the computer-algebra parts as hooks (decision 12); the handler calls `weighted` (carried out: `weighted` returns the pair `(p·f, (1 − p)·f)`; the forms of p in `language/expression_forms.py` without computer algebra; the case split in `distribution/state_parts.py`; the hooks `_integral_from_zero`, `_euler_operator`, `_substitute_scaled`, decided in #611, on GiNaC through the bindings 0.0.11, #613) | the counter-operator tests, unchanged |
| 10 | **Rules through the interface** | `rules/common.py`, the modules of the upper and the lower rule and `invariant_verification.py` call the interface verdicts on the objects (no `str()` round trip, no `to_product_form`; `ClosedForm` goes, decision 29); layering test: `analysis/instructionhandler` and `analysis/loops/rules` import neither SymPy nor `prodigy.distribution.gf` | the rule tests, unchanged |
| 11 | **`Measure` and `GeneratingFunction` as types** (the shared protocol was removed again, decision 14 as revised) | `measure.py` (`Measure`, `GFMeasure`, `MassKnowledge`, the constructors of the induction, §4.2), `transformable.py`; `ProgramState` generic; one set of handlers typed against `Transformable`, the query and loop handlers against `Measure`; the escape `as_unproven_measure` for the loop handler (decision 15); templates, candidates and residuals typed as `GeneratingFunction`, which keeps implementing the deprecated `Distribution` until v0.8.0 (a structural change, not a rename: out of the decision above); `explicit.Measure` → `WeightTable` (decision 13); `Candidate.value` typed | the allowlist test for `GFMeasure.of` and for proofs of non-negativity; mypy on the generic handlers |
| 12 | **Shape hooks** | the normal form of assignments and guards in shared code, computed once per AST node; the shape hooks with defaults from today's hooks, in today's order; `Declined(reason)` instead of `None` (§4.6) | unit tests per shape on both engines |
| 13 | **The product-form backend on FLINT** | `gf/product_form/` from `ProductFormSeries` and egcalc's operations, on FLINT polynomials, never cancelling; `D` composed by the planner (decision 9); the unknowns of a template as linear ring variables, the residuals in one silent pass through the generic handlers; `GFCalculus.run` and egcalc's dispatch removed; `linear-program-search` and the `exact_mass` of the lower rule decide through interface verdicts on the backend; `_numerator_over(D)`; geometric sampling inside the loop body (decision 22, §4.6): the planner forces the factor `1 − (1−q)·X`, the backend declines any other factor with the reason | differential tests (the fuzzer on `TEMPLATE_CALCULUS`: product form against SymPy and GiNaC); tests on generic members of the class of decision 22 and on its declines; the timing of decision 17; golden: the only allowed differences are strengthened results (a loop that gets bounds where it was `unknown`), each listed one by one in the PR, and every other difference blocks the merge |
| 14 | **Rule PR 3b of #552**: the linear program as a candidate generator | the linear program becomes the generator `LinearProgramSearch` of `linear-program-search`; `upper_bound_by_superinvariant` and `lower_bound_by_finite_subinvariant` decide its certificates on the product form; `verify_certificate` removed; `QueryBound` unified with `analysis.values.Interval`, the JSON output unchanged (decision 25); no re-check on SymPy or GiNaC (decision 10) | as planned in #552 |
| 15 | **Cleanup**, the last PR of v0.7.0 (planned in #511) | the #511 re-export modules: already removed in PR 5, no forwarding; `Distribution` documented as deprecated (removed in v0.8.0); `architecture.md`: representation × engine, the second representation, the terms engine, representation and backend; a test that every deprecated name of `Distribution` warns | – |

**As implemented (PR 10, rules through the interface).**
- The obligation chains (`gf/rules/obligations.py`) take distribution objects; `ClosedForm` is a private reading
  (`_Reading`) of the chains. `has_finite_mass()` returns `Verdict[str]`; `MassVerdict` is removed, and a rule
  that needs the value asks `mass()` after a proven verdict (`rules/common.finite_mass`).
- New interface verdicts: `converges_on_unit_polydisc()` (criterion (A), the *open* polydisc) and
  `has_mass_at_most(other)` (`|self| ≤ |other|`; the shared case analysis requires two finite masses, the engine
  hook `_non_negative_at_one` decides the sign of the value at 1 of `other − self`, exactly or not at all).
- No arithmetic on masses in the analysis: residuals are masses of measures (`(g − lower).mass()`,
  `rules/common.missing_mass`), in the lower rule, the exploration, the fallback of `linear-program-search` and
  the language-model loop; the lower rule's residual is the smaller of `|Ψ(ν) − ν|` and `|g − ⟨ν⟩_¬G|` where
  `has_mass_at_most` decides it, else `min(…)` of the language. `lower_bound_by_iteration` takes a result.
- The upper rule writes the label of its order premise (`occupation_time_step(I) ⪯ I: ` and the verdict's
  reason); `leq`'s reason names no sides.
- Parameter proposals are engine hooks behind `parameter_proposals(other)` and `substitute_parameters(values)`:
  SymPy's `solve`; GiNaC's `solve_parameters` (bindings 0.1.2, `lsolve` on the coefficients) for systems linear in
  the parameters, and "not implemented" with the reason for nonlinear ones (LKlinke/prodigy-ginac-bindings#44). The
  proposals stay proposals: the exact fixed-point check decides.
- Layering test: `analysis/instructionhandler`, `analysis/loops/rules`, `analysis/loops/common.py` and
  `invariant_verification.py` import neither SymPy nor `prodigy.distribution.gf`.
- Removed, no forwarding: `MassVerdict`, `ClosedForm`, `analysis.values.sym` (a test helper now),
  `loops.common._mass` and `InvariantLike`, `rules.common.as_exact` and `finite_mass_verdict`, the lower rule's
  `exact_mass`, `_mass` and `decide_nonneg`, `exp_polynomial_value_at_one`.

**As implemented (PR 11, in parts).** Decided: PR 11 comes in four parts, 11a the method names, 11b preparations,
11c the types, 11d the removal of `Distribution`, with a small PR on refuted fixed points before 11c.

*11a, the method names of §5*, without aliases or forwarding and without a change of behaviour:

| Old | New |
|---|---|
| `get_variables()`, `get_parameters()`, `get_symbols()` | the properties `variables`, `parameters`, `symbols` (frozen sets) |
| `set_variables`, `set_parameters` | `with_variables`, `with_parameters` |
| `get_fresh_variable(exclude)` | `fresh_variable(avoid)` |
| `filter`, `filter_state` | `restrict`, `restrict_to` |
| `update(BinopExpr(Binop.EQ, VarExpr(x), e))` | `assign(x, e)` |
| `update_iid(sampled, count, x)` | `assign_iid_sum(x, sampled, count)` |
| `marginal(…, method=MarginalType.EXCLUDE)` | `eliminate(…)`; `MarginalType` is removed |
| `checked_marginal`, `finite_support` | `finite_marginal`, `finite_values` |
| `normalize` | `normalized` |
| `approximate`, `hadamard_product` | `partial_sums`, `coefficientwise_product` |
| `has_non_finite_value` | `has_infinite_value` |
| `evaluate`, `evaluate_condition` | `value_in`, `holds_in` |
| `copy(deep)` | `copy()` (the argument had no effect) |
| `from_expr(text, *variables)` | `parse(text, *variables)` |
| `query_marginal`, `approximate_unilaterally`, `without_computed_terms`, `native_coefficients` | `_query_marginal`, `_partial_sums_in`, `_without_computed_terms`, `_native_coefficients` |
| hooks `_marginal(…, method)`, `_filter_relation`, `_arithmetic_progression`, `_probability_mass` | `_keep` and `_eliminate`, `_restrict_relation`, `_restrict_residue`, `_value_at_one` |

`parse` keeps its variables as separate arguments, like `one` and `from_expression`.

*11b, preparations without the new types*, without a change of results:

- `eliminate` may be given every variable. The result is the total, a function without variables; a total that the
  language cannot write is "not implemented". The violation mass of `observe` is one elimination, of every variable or,
  in the equivalence check, of every variable except the second-order ones. `Distribution.constant` is removed.
- `sample_from(variable, distribution)` draws a variable from a computed distribution: the call with constant arguments
  and `x = sample(d)` use it. It raises `ValueError` if the distribution has another variable, so the state needs no
  product of measures. The violation mass of a function body is scaled by the mass of the state. The test distribution
  of the equivalence check is built as one function.
- The step of the iteration takes both parts from `split`. The exit part of an invariant has one definition,
  `rules/operators.exit_part`; it stays a difference, because `split` filters the complement of a tail guard `x > c`
  and SymPy prints that result in another form in some cases.
- `explicit.Measure` is `WeightTable`.
- `Candidate[V]` with V a generating function or a program: its generator parses it, `text` is the candidate as
  proposed. The generator of a second-order superinvariant is `UserProgram`.

`value_in` and `holds_in` followed in a PR of their own, because a shared evaluation changes results: they are functions
of `prodigy.language.evaluation` (§5.4), without an engine. They compare exact values, also where a side is negative,
fractional or irrational in a state, and an undefined value is an error. Before, the engines evaluated such a side
themselves: for `y*y/2` and `y = 1`, the unfolding of a guard rounded SymPy's 1/2 down to 0, and GiNaC refused it.

*11c, the types* (§4.2, §4.7, §4.10), without a change of results on a proven input of mass at most 1:

- `Measure` is the mathematical object and says nothing about generating functions: its contracts speak of weights and
  states, and each would make sense for a table of weights. `generating_function` is a property of `GFMeasure` only, so
  mypy refuses `measure.generating_function`. What works on a formula goes through one helper,
  `function_of(measure, operation)`, the one place that asks how a measure is held. `representation_converges` is the one
  method that names the representation: the proof rules need the answer (#276), and a table would always say yes.
- `measure.py` with `Measure`, `GFMeasure` and `MassKnowledge`; `transformable.py` with the protocol and the type
  variable `T`, which is a measure or a generating function. `ProgramState[T]`, `Frame.run` and the handlers of the
  statements are generic; mypy checks each for both types. The dispatch is a `match` instead of the table `HANDLERS`.
- A loop, a query and a `dist` value are defined on measures only. `context.on_measures` passes a state of measures on
  as it is; a state of functions, reached only while a candidate is checked, goes through `as_unproven_measure` and comes
  back as functions. The other callers of the escape: an invariant whose sign is undecided (the bound is `unknown`), a
  draw from a generating function that is not proven to be one (the same), a closed form that the browser sends back.
  A measure computed from an unproven one keeps the reason, and a run with a guarantee never ends with one.
- **The loop rules work on measures only** and use the methods of `Measure`; `analysis/loops/rules/` knows no generating
  function (a layering test). Ψ(I) ⪯ I is `image.is_less_or_equal(I)`, the order and the gap of the lower rule are one
  question (`image.remainder(nu)`), and `GFMeasure` answers them as before, with the sign of a difference of functions.
  Whether a closed form stands for its weights (the series identity, #276) is `representation_converges()`. A measure that
  is not proven to be one gets no guarantee from any rule.
- The strategy converts its candidate before it applies a rule. What is decided on the formula is in
  `invariants/exact/candidate.py`: Ψ with parameters to solve for, the fixed-point equation, which can refute a candidate
  of undecided sign, and the conversion. Without a measure no rule applies (`fixed_point.without_a_measure`).
  `SharedPremises` holds the measure, its mass and the series identity, decided once for both rules.
- The residual of the lower rule is the gap `|Ψ(ν)| − |ν|`, without `min(…)`: no statement creates mass, so the gap is at
  most `|g| − |⟨ν⟩_¬G|` (the proof is in the docstring of the rule). The missing mass is used if the gap is not known.
- `proven_input(function, program)` proves the input; `compute_discrete_distribution` takes a measure, proves nothing,
  and returns two. It refuses a measure without a proof, without known finite mass, or proven for other parameters.
- Measures have no difference and no product. `scale` and `/` refuse a negative number, `condition` a violation mass
  above 1 (an input of mass above 1; before, the result was a negative "probability").
- `Distribution` still names the shared methods. It is removed in 11d, with the type-only import of
  `GeneratingFunction` in `distribution.py`.

| Old | New |
|---|---|
| `compute_discrete_distribution(program, function, config)` | `compute_discrete_distribution(program, proven_input(function, program), config)`; the outputs are measures, `.generating_function` is the function |
| `validate_input_distribution(function, program)` | `proven_input(function, program)`, which returns the measure |
| `function.declare_finite_measure()` | `measure.with_finite_mass()` |
| `factory.one(…)` as the state of a program | `GFMeasure.one(factory, …)` |
| `analyzer.HANDLERS` | the `match` in `analyzer`; `analyzer.QUERIES` lists the queries |
| `bounds_of_fixed_point(…, result, equation, scope)` | without `result`, which is in `FixedPointBounds.result` |
| `upper_bound_of_fixed_point(equation, premises, result)`, the same for the lower rule | the third argument is the guard of the loop |
| `OccupationTimes.zero(start, no_violation=None)` | `OccupationTimes.zero(start, no_violation)`, required |
| `rules.common.non_negative(config, variables, I)` | `candidate.candidate_measure(config, variables, I)`, the measure or why there is none |
| `SharedPremises.decide(config, variables, loop, I, scope)` | `SharedPremises.decide(I, variables, loop, scope)` for a measure I |
| `upper_bound_by_superinvariant(frame, loop, g, function, config)`, `lower_bound_by_finite_subinvariant(frame, loop, g, function)` | the candidate is a measure; the first has no `config` |
| `rules.operators.is_occupation_time_fixed_point` | `candidate.is_occupation_time_fixed_point` |
| `occupation_time_step(frame, loop, distribution, I)` on the function of a candidate | `candidate.step_of_candidate(frame, loop, distribution, I)` |
| `values["difference"]` of the lower rule | `values["image"]`, the measure Ψ(ν) |

*Measures only* (after 11c, before 11d; decision 14, §4.10):

- `transformable.py`, the type variable `T`, `context.on_measures` and the forks on the type in the handlers of calls and
  draws are gone. `ProgramState` holds two measures.
- `occupation_time_step` returns the image, the violation mass and the guarantee of one run; the second run of the body
  for V(I) and the parameter that passed the guarantee from the generator to the rules are gone.
- `Candidate.bounds` replaces `Candidate.equation` and `Candidate.scope_kind`: what the rules say, not what the
  generator found on a formula.
- Results that changed: `rational-function-enumeration`, and with it `auto`, accept an `observe` in the body (before, "not
  implemented"), since the violation mass comes with the run; an inner invariant with a negative coefficient is refuted
  by name if the outer candidate is proven to be a measure (before, the outer candidate was "not proven" without that
  reason).

| Old | New |
|---|---|
| `distribution.transformable` (`Transformable`, `T`) | removed; statements take `Measure` |
| `ProgramState[T]` | `ProgramState` |
| `context.on_measures(state, run)` | removed; a state holds measures |
| `occupation_time_step(…) -> Measure`, `violation_step(…) -> Measure` | `occupation_time_step(…) -> OccupationStep` with `image`, `violation`, `body` |
| `candidate.step_of_candidate(…) -> GeneratingFunction` | `… -> CandidateStep` with `candidate`, `image`, `body`, `equation()` |
| `candidate.is_occupation_time_fixed_point(frame, loop, g, I)` | `fixed_point.bounds_of_fixed_point(frame, loop, g, I).equation` |
| `bounds_of_fixed_point(frame, loop, I, equation, scope_kind)` | `bounds_of_fixed_point(frame, loop, g, I)` |
| `SharedPremises.decide(frame, I, loop, scope_kind)` | `SharedPremises.decide(frame, loop, g, I)`, which runs the body |
| `Candidate.equation`, `Candidate.scope_kind` | `Candidate.bounds` |
| `OccupationTimes.zero(start, no_violation)` | `OccupationTimes.zero(start)` |

**Order and parallelism.** The verdict PR comes first: everything uses its names. The removal of the alias lands
before the rename (or as the first commit of the rename PR; no commit may have both meanings). The rename comes
early, so that every later PR is written in `gf/` with the new names. The two naming PRs follow for the same reason:
the results PR, the rules PR and rule PR 3b then touch the loop layer only under its new names. The first naming PR
comes before the results PR and the rules PR, which edit the same rule modules; the second touches the strategies,
the front ends and the catalog, and may run beside the results and handler PRs. The short-form PR follows the second
naming PR, whose names it abbreviates, and touches the name resolution, the CLI commands (decision 34) and the docs; it may
run beside the results and handler PRs as well. Then the results PR, the two handler PRs and the rules PR; the rules
PR touches other files than the handler PRs and may run beside them. The type split needs the handler and rules PRs,
because the handlers must call only interface methods before a measure stops being a generating function. **Types
first (decision 16):** the shape hooks, the product-form backend and rule PR 3b come after the type split and are
written on the new types; the shape-hook PR touches the shared logic and not `measure.py`, so it may run beside the
type split. If v0.7.0 must be cut short, the results PR (results stay today's text for one more release) and the
short-form PR can move to v0.8.0; every other PR is on the path to rule PR 3b.

**Where rule PR 3b fits:** fourteenth, after the product-form backend, which it uses as the representation of its
candidates. The later parts of rule PR 3 (the one path after the loop, then the explicit and the
generating-function sides of the remaining sites, `loop-rules.md` §4) build on it unchanged.

### 7.2 Removing the alias, the renames, and how old callers fail (decisions 2 and 11)

`GeneratingFunction` is today the deprecated alias of `SympyPGF`, promised until v0.8.0 (defined in
`pgf/sympy/engine.py:668`, re-exported by `generating_function.py`, used by six test files including
`tests/conftest.py`, and by `architecture.md`; it emits no warning). The maintainer accepts breaking that promise,
because the name is needed for the signed type in v0.7.0. Two steps make sure the name never has two meanings at the
same time:

1. **The removal PR** deletes the alias and the module `prodigy/distribution/generating_function.py` (which
   was due at the end of v0.7.0 anyway) and moves every use to `SympyPGF`. Afterwards no commit defines the
   name: a grep for its definition finds nothing.
2. **The rename PR**, branched after the removal is merged, gives the name its new meaning
   (`PGF` → `GeneratingFunction`) together with the other renames and the package `gf/`.

How old callers fail — loudly, never silently:

- `from prodigy.distribution.generating_function import GeneratingFunction` (or `SympyPGF`) →
  `ModuleNotFoundError`; the release notes name the replacement.
- `from prodigy.distribution.gf.sympy.engine import GeneratingFunction` → `ImportError`. PRs 2 to 4 answered it
  with a message that named the replacement (`REMOVED_ALIAS_MESSAGE`, from the module's `__getattr__`); PR 5
  removed that with the rest of the forwarding (decided: no deprecation period), so it is Python's own
  `ImportError`, and `prodigy.distribution.pgf` does not exist any more.
- The new class lives only at new paths (`prodigy.distribution.GeneratingFunction`, defined in `gf/`), which old
  code cannot have imported, so an old `isinstance(x, GeneratingFunction)` cannot silently change its meaning.
- Calling the new abstract class (`GeneratingFunction("x/2", "x")`) raises `TypeError`, with a message from its
  `__new__` that names `SympyGF`.

The other old names were removed, no forwarding (decided: no deprecation period; PR 3 had kept them as
deprecated names until PR 5): `PGF`, `SympyPGF`, `GinacPGF`, `FPS`, `ProdigyPGF`, `GeneratingFunctionSettings`
give an `ImportError`, and the old module paths under `prodigy.distribution.pgf`, the #511 re-export modules
(`prodigy.distribution.equality`, …) and `prodigy.pgcl` (#446) a `ModuleNotFoundError`. Class and module names
appear in outputs only in tracebacks, which golden masks, so the renames leave golden unchanged.

### 7.3 The loop names, and how old decisions fail (decisions 23 to 32)

**Which PR renames what.** The first naming PR renames what the strategies are built from: the rules and their
modules, the operators, the rule constants and obligation labels, and "occupation time" in the identifiers,
docstrings and messages of `analysis/loops`. It dissolves the exact fixed point and writes the naming rules into
`architecture.md` and `CLAUDE.md`. The second naming PR renames what users see and type: the strategies, their
groups, texts and parameters, the roles `CandidateGenerator` and `LoopStrategy` with the generators, the exploration
mode, the CLI commands, the GUI, the catalog, the benchmarks' cases and the docs. The short-form PR after them adds
the short forms and the shell completion (decisions 31 and 32). Rule PR 3b turns today's linear program into
`LinearProgramSearch`, the generator of `linear-program-search`.

**Dissolving the exact fixed point changes no result.** The strategy computes Ψ(I) and decides `I = Ψ(I)` once,
as today, and passes the image and the proven equation to both rules. Each obligation is decided once
(`nonneg(I)`, the finite mass, the series identity), and the strategy writes the evidence, the messages and the
certificate in today's order. The equation is both rules' order obligation: `Ψ(I) ⪯ I` for the upper rule,
`I ⪯ Ψ(I)` for the lower one.

- The upper rule allows an exactly analysed or over-approximated body, as `park` does today. It takes over the
  side condition that today only the exact rule checks: the check of #393 (`exit_part_converges`) for an upper
  bound whose series identity rests on a formal loop body. No strategy calls `park` today (only `park_program`),
  so this changes no result.
- The lower rule keeps today's conditions for a subinvariant: a loop-free body (`LOOP_FREE_BODY`) and no
  `observe` in it. For a candidate whose equation is proven, it needs only an exactly analysed body, the
  condition under which today's exact rule concludes `⪰` (the theorem in its docstring). Its residual,
  `min(mass(g) − mass([¬G]I), mass(Ψ(I)) − mass(I))`, is then 0 by the equation, so it computes no residual with
  egcalc.
- So the bounds are equal, and the result exact, exactly where today's rule says exact (body exact, mass
  finite), and only the upper bound remains where today's rule gives only that (body over-approximated, mass
  infinite or undecided).

A test per row of today's guarantee table (body exact, over- or under-approximated; sign proven, refuted or
undecided; mass finite, infinite or undecided; with and without a series identity) shows that the pair gives
today's guarantee and today's messages, up to the rename map.

**How old decisions fail.** The plan was that every old strategy name stays a deprecated alias until v0.8.0, through
one alias table in the registry. Decided instead: removed, no forwarding (no deprecation period). An old name is an
unknown strategy wherever decisions are read (`--loop`, `--decisions`, the catalog's `decisions`, the requests of
the GUI): the error "Unknown loop strategy 'unroll'. Known strategies: auto, …" lists the known names. The table
below is the one of the release notes.

| Old decision | New decision |
|---|---|
| `invariant` (`invariant` or `invariant_file`) | `check-program-equivalence`, same parameters |
| `evt_invariant` (`invariant`) | `check-occupation-invariant`, same parameter |
| `evt_synthesis` (`candidate`, `max_degree`, `time_limit`, `template_time_limit`) | `rational-function-enumeration`, same parameters |
| `ai_invariant` with `form=evt_invariant` (the default) and `attempts` | `ask-language-model-for-superinvariant` with `attempts` |
| `ai_invariant` with `form=evt_subinvariant` and `attempts` | `ask-language-model-for-subinvariant` with `attempts` |
| `unroll` (`iterations`) | `iterate` with `iterations` |
| `mass_threshold` (`threshold`, optional `max_iterations`) | `iterate` with `threshold` and `iterations=max_iterations`; without a cap `iterations=unlimited`, a value allowed only together with a threshold, so the old decision keeps its meaning |
| `evt_subinvariant` (`subinvariant`) | `check-finite-occupation-subinvariant`, same parameter |
| `evt_sandwich` | `linear-program-search` |
| `evt_iterate` (`iterations`) | the exploration mode `explore-occupation-times` with `iterations`: the same lower bound and the same exploration as today |
| `auto` | `auto`, unchanged |

- **GUI.** The GUI keeps decisions in `localStorage`: the setups of both modes, the `graveyard` of loops that
  are gone for now, and `compareDecisionsB`; `restoreSetup` restores them unchanged. A saved decision whose
  strategy the server does not offer (`unknownStrategy` in `mode-setup.js`) is replaced on its loop's card by the
  default strategy, and the card says so with a warning glyph and text until another strategy is chosen.
  `/api/meta` has no alias table.
- **CLI.** The commands `evt_sandwich` and `evt_lower_bound` became `linear_program_search` and
  `check_finite_occupation_subinvariant` in PR 5, and are removed by decision 34 (`prodigy analyze --loop 0=lps`
  and `0=cfos:subinvariant=…` run their strategies); the old commands are unknown (removed, no forwarding), and so is the
  option `--pos-heuristic` (now `--positivity-rule`). `invariant_synthesis` kept its name in PR 5 and is `synthesize` by decision 34 (it checks an occupation invariant with `--invariant` and
  enumerates rational functions otherwise); its texts change. `prodigy strategies` (`loop_strategies` before decision 34) lists the strategies by
  the new groups and the exploration mode apart. The interactive menu numbers its entries in the same order
  (`auto` 1, then the groups, `iterate` with two entries, the exploration mode last; `tests/analysis/
  test_removed_names.py` pins them) instead of keeping the keys of v0.6, which had no meaning without the aliases.
- **Python names.** The old modules and names (`rules/kleene.py`, `park`, `park_program`, `lower_induction`,
  `evt_operator`, `transformer`, `cav_phi`, `loop_step`, `Source`, `Preset`, the generator classes, the candidate
  kinds, `exact_fixed_point`, …) were removed, no forwarding.
- **Catalog and benchmarks.** The sidecars of `pgfexamples` (their `decisions`, and strategy names in their
  `summary`), `pgfexamples/hard_distributions/README.md`, the task map of `prodigy/examples/schema.py` (the task
  `bounds` runs `linear-program-search`), `prodigy/examples/model.py` and `benchmarks/golden_cases.py` use the
  new names. `prodigy/examples/legacy.py` keeps reading old names, because it converts old files.
- **Tests.** Old names fail with the normal error (`tests/analysis/test_removed_names.py`): every old strategy
  name is unknown and the error lists the known ones, also through `--loop` and `--decisions`; the old CLI
  commands are unknown; the old Python names and modules fail; a frontend test restores a saved setup with an old
  name and finds it unknown; the menu numbers select the strategies above.

**Short forms (decisions 31, 32 and 34).** The registry derives the short form of every strategy and of the exploration
mode by the rule of decision 32, or takes its listed exception; a strategy whose name or short form clashes with a
registered one is refused, so the strategies of extensions follow the same rule. The commands are single words and
have no short forms (decision 34). A name is resolved once, where decisions are read: first as a long
name, then as a short form; there is no alias step. Short forms are matched exactly, the dash of `ai-sup` and
`ai-sub` included. Short forms are no aliases of old names: they do not warn and stay. Loop records, JSON output,
certificates and the GUI print the long name. `prodigy strategies` shows the short form beside each name (and in its
JSON). Shell completion comes from Click
(8.1 or later; bash, zsh and fish): the docs (`cli.rst`, README) give the line that activates it, for zsh
`eval "$(_PRODIGY_COMPLETE=zsh_source prodigy)"`, and the `--loop` option completes the strategy names after `ID=`.
Completion offers the long names; short forms are accepted but not offered.
As implemented (PR 6): one helper, `prodigy/util/short_forms.py`, holds the rule and a namespace of names and short
forms; the strategies with the exploration mode are its one namespace (exceptions in `loops/registry.py`). A name
registered later whose rule form equals a registered short form takes the longer form of the rule; the registered
name keeps its own. A short form is resolved to the long name when a decision is read (`read_decision`), so the
records hold the long name. The listings show a short form only where it differs from the name. bash splits words at
`=`, so its completion joins `0 = it` back to `0=it` and returns only the part bash replaces.

**Golden for the naming PRs.** They change names in the output and nothing else: strategy names in loop records and
JSON, rule names and obligation labels in certificates (today `"rule": "Park + finite-mass lower induction"`), and
"occupation time" and the mathematicians' names in messages. `benchmarks/golden.py` gets a rename map (old and new
strings, part of each PR), which it applies to the masked reference before it compares. Golden passes if the new
output equals the renamed reference byte for byte; any other difference blocks the merge. The release notes list the
map, because the JSON output changes for scripts that read strategy names.


**Leftover search**, stated in each naming PR: every old name of §6 and of the alias table, and `EVT`, `evt`,
"visiting time", `Kleene`, `Park`, `Kozen`, "lower induction", `Source`, `Preset` and `sandwich` outside the
reference lines of docstrings, in

- the code: `prodigy/`, with identifiers, strings, messages, the `--help` texts, `LOOP_OPTION_HELP` and
  `cli/output.py`;
- the tests, file names included;
- the GUI: `prodigy/web/static/app/**` (strategy names, group keys and titles, `GUI_DEFAULTS`, labels, the
  exploration component and its file name `evt-exploration.js`), `prodigy/web/templates`, `prodigy/web/*.py`
  and `/api/meta`;
- the docs: `docs/source/*.md` and `*.rst` (`loop-rules.md`, `gui.md`, `cli.rst`, `examples.md`,
  `architecture.md`), the generated API pages and `README.md`;
- the catalog: `pgfexamples/**` (sidecars and READMEs) and `prodigy/examples/*.py`;
- the benchmarks: `benchmarks/golden_cases.py` (with the benchmark set `BENCH`) and `golden_runner.py`;
- saved decision JSON: an old name fails (the tests of the removed names) and the release notes list old → new.

Today about 1,300 lines mention EVT or visiting times: 653 in the docs, 260 in `prodigy/analysis`, 242 in the
tests, 71 in the web GUI, and the rest in the CLI, the catalog and the benchmarks.

### 7.4 Deferred

To v0.8.0:

- removal of `Distribution` (text operands, the deprecated names, the forwarding packages and the old loop names
  were removed in v0.7.0 already: no deprecation period, §7.1);
- mass knowledge per object, the context variable removed (a behaviour change, measured by golden);
- `is_literally_zero` callers moved to `is_zero` where a proof is wanted (behaviour change, measured);
- `upper_bound_by_superinvariant`, and the strategies that compute Ψ(I) of a candidate, prove `I ⪰ 0` first
  (decision 15), measured by golden;
- real superinvariants for `ask-language-model-for-superinvariant`: it accepts `Ψ(I) ⪯ I`, decided by
  `upper_bound_by_superinvariant`, not only the equation `I = Ψ(I)` (decision 28; the issue is opened
  separately);
- **#559**: the fragment in `language/fragments.py`; `is_absolutely_summable` as a chain in `gf/rules/`
  (boundary points, factorisation, substitution of `x^r`, coefficient dominance, Schur–Cohn for one-variable
  factors), with refutations only where the paper gives a witness; the signed rule in `loops/rules/` applies the
  generic handlers to the candidate, a `GeneratingFunction`, after the `ℓ¹` check;
- the product form as a representation the user can choose, on the user's engine (decision 10), and continuing
  on the closed form when a run leaves the product form (decision 9);
- the measurement whether SymPy or GiNaC can replace the product form after #569–#571 (`architecture.md`, T14
  step 3); if they are fast enough, the product form shrinks to a representation inside the kernel (#417) or goes.

Later, without a release yet:

- a sound numeric backend: finite weight tables with truncation as lower bounds and directed rounding or
  interval arithmetic, so that numbers from tables count as proven bounds (decision 13; the issue is opened
  separately).

---

## 8. Decisions and risks

### 8.1 Decided (4 December 2026)

Decisions 1 to 17 answer the open questions of the first version, decisions 18 to 22 the questions the second
version left open, decisions 23 to 29 are the naming round, and decisions 30 to 32 settle the names proposed
after it, the short forms included. Each entry gives the question, the rule the maintainer decided, and where the
design carries it out. No question is open (§8.2).

**Decision 1 — Measure and generating function: composition or inheritance?**
Decided: composition. A measure holds a generating function; neither type inherits from the other (§4.2,
§4.5). Carried out by the type-split PR.

**Decision 2 — The name of the signed type.**
Decided: rename now, in v0.7.0: `PGF` → `GeneratingFunction`, `SympyPGF` → `SympyGF`, `GinacPGF` → `GinacGF`.
The deprecated alias `GeneratingFunction = SympyPGF` is removed in v0.7.0; the maintainer accepts breaking its
promise. The alias goes in its own PR before the rename, so the name never has two meanings at once, and old
callers fail with an `ImportError` that names the replacement (§7.2). Carried out by the alias-removal and
rename PRs.

**Decision 3 — Measures with infinite mass: one type or a subtype for finite mass?**
Decided: one `Measure` type; mass knowledge is a value on it (`MassKnowledge`); `has_finite_mass()` is the
verdict (§4.7). The type-split PR adds the field; per-object knowledge replaces the context variable in v0.8.0.

**Decision 4 — How safe must a verdict be?**
Decided: `__bool__` raises, mypy runs with `strict_equality`, and the three separate classes `Proven`, `Refuted`
and `Undecided` exist already in v0.7.0, because decision 5 reads verdicts with `match` (§4.8). Carried out by the
verdict PR.

**Decision 5 — The operators.**
Decided: named methods are the API; the operators are shorthand for them, as operator overloading is in C++.
`a + b` adds; a number times a measure, or a measure divided by a number, scales (factor ≥ 0 on measures, any
factor on generating functions); a generating function times a generating function is `times`; `-` exists only
on generating functions; `mix` may be written `w*f + (1-w)*g`; no operand is text. `<=`, `<`, `>=` and `>` return
the three-valued verdict: measures are only partially ordered, and sorting them is a bug that now raises; the PR
searches for places that sort measures or take their `min` or `max`. `==` stays ordinary structural equality and
returns `bool` (for dicts, sets and `in`); semantic equality is `is_equal`, three-valued (§4.9). Carried out by the
verdict PR (comparisons) and the first handler PR (arithmetic).

**Decision 6 — Results: strings or a typed value?**
Decided: results are expressions of the language (its AST), not raw strings. A separate value type exists only
where the AST cannot express a result. First an inventory of what results can contain that the AST cannot
express; each gap is either added to the AST or reported explicitly as not representable (§4.11, §5.7; which
gaps are added is decision 18). Carried out by the results PR.

**Decision 7 — What does "engine" mean?**
Decided: the engine is the arithmetic or computer algebra that computes on expressions: SymPy, GiNaC, FLINT.
The product form is not an engine but a representation that uses an engine. A backend is one representation on
one engine (§3). The cleanup PR writes this into `architecture.md`.

**Decision 8 — Where is egcalc cut?**
Decided: hooks per statement shape (shift, constant, monus, one-variable relation, residue class, …), with
defaults for the closed forms built from today's hooks, so the output stays byte-identical; the product form
declines with a reason. §4.6 shows with `x := x + 1` why the temporary variables of today's path leave the product
form. Carried out by the shape-hook PR.

**Decision 9 — The denominator `D`, and leaving the product form.**
Decided: `D` is composed of the factors of the input distribution (if the input is not in product form, the
product form does not apply), the factors of the synthesis template, and the factors that sampling statements
introduce (`geometric(1/3)` → `1 − 2/3·X`). A run that leaves the product form ends in "not implemented" naming the
construct in v0.7.0; continuing on the closed form is v0.8.0 (§4.6). Geometric sampling inside the loop body is
decision 22. Carried out by the product-form PR.

**Decision 10 — Re-checking certificates, and the arithmetic of the product form.**
Decided: no run-time re-check of certificates on SymPy or GiNaC; cross-checking belongs in the differential
tests. The polynomial arithmetic of the product form runs on FLINT now (no own `Fraction` dicts) and, long-term,
on the engine the user chose (§4.6). Carried out by the product-form PR and rule PR 3b.

**Decision 11 — The package name.**
Decided: `prodigy/distribution/pgf/` becomes `gf/` in v0.7.0, together with the class renames, with forwarding
modules for one release (§7.2). Carried out by the rename PR.

**Decision 12 — The counter operators.**
Decided: `counter_operators.py` and the case split of `state_dependent.py` move into the shared distribution
logic in v0.7.0: the statement `weighted`, with the computer-algebra parts as hooks. Carried out by the second
handler PR (PR 9); by #611 the only computer-algebra part that can fail, the integral from 0, is an engine hook, with
no shared integration kernel and no SymPy for GiNaC.

**Decision 13 — `explicit`: a representation or a planner?**
Decided: a planner only in v0.7.0; its type is renamed `WeightTable`. A sound numeric backend (finite tables with
truncation as lower bounds, and directed rounding or intervals) is listed for later (§7.4); the issue is opened
separately. The rename is in the type-split PR.

**Decision 14 — The handlers.**
Decided first: one set of instruction handlers, written against a shared protocol `Transformable`, for measures and
generating functions alike; carried out by the type-split PR (11c). Revised on #572 after 11c: statements, queries, loops
and rules run on `Measure` only (§4.10).
1. The type variable, the protocol and the wrappers between the two types go, without aliases.
2. A `GeneratingFunction` goes through a loop body in exactly one function: a generating function in, a generating
   function out, wrapped as an unproven measure only inside. Its result may propose or refute, never prove. The
   exception is accepted for now; #635 tracks whether it shows a missing concept.
3. A rule takes a proven `Measure` and runs the body itself. One run returns the image, the violation mass and the
   guarantee of the body together.
4. A candidate without parameters to solve is converted to a measure first, so that its body runs once.

**Decision 15 — `upper_bound_by_superinvariant` (today `park`) computes Ψ(I) before `I ⪰ 0` is proven.**
Decided: in v0.7.0 one named, tested escape (`as_unproven_measure`) keeps today's order; in v0.8.0 the rule, and
every strategy that computes Ψ(I) of a candidate, proves `I ⪰ 0` first, and golden measures the change (§4.10).
The escape is in the type-split PR. Carried out in v0.7.0 with the revision of decision 14: the sign comes first, and
the body runs on the measure. The escape stays for the one function on formulas (§4.10) and for measures that get no
guarantee anyway; `tests/test_measure_construction.py` lists its callers.

**Decision 16 — Order of the PRs.**
Decided: types first. The type split, with the renames of decisions 2 and 11, comes before the product-form
backend and rule PR 3b; the backend and the linear program are built directly on the new types (§7.1).

**Decision 17 — Speed of the linear program through the generic handlers.**
Decided: the goal is today's speed, the alarm is at twice today's time, on the examples of `loop-rules.md` §7.
Required: the product form never cancels or simplifies; no text round trips; the shape of each statement is
classified once per AST node (cached); the inner runs are silent (no messages, no steps); all unknowns run in one
pass if possible (coefficients linear in the unknowns, the body's semantics linear). The check asked for: one
pass is possible (§4.6), and egcalc does not do it today, it runs the body once per basis numerator
(`synthesis.py:155–162`). Above twice today's time, a profiler finds the cause and the fix goes into the generic
path; there is no special path for the linear program. Carried out by the product-form PR.

**Decision 18 — Which gaps of §5.7 go into the language?**
Decided: the elementary functions `exp`, `log`, `sqrt`, `sin`, `cos` and `tan`, the functions `min` and `max`,
and `pi` as a named real constant. No imaginary unit: the language has no complex numbers, so a closed form with
complex roots of unity stays `NotRepresentable` and is printed as `not representable in the language: complex
number` (§5.7). Carried out by PR 7a (the language) and PR 7b (the results).

**Decision 19 — Printing results in `.ppy` syntax.**
First decided: not in v0.7.0, each result printed by the engine that computed it. Revised on 9.12. (#572,
PR 7b): every result is printed in `.ppy` syntax from the AST, identically on both engines: the engine's
canonical form, `to_expression`, the normal form, the printer (§4.11). The display simplification is removed;
golden reviews the change once.

**Decision 20 — The old verdict constructors.**
Decided: the verdict PR replaces `Verdict.proven(…)`, `Verdict.refuted(…)` and `Verdict.undecided(…)` by
`Proven(…)`, `Refuted(…)` and `Undecided(…)`; external callers get an `AttributeError`, and the release notes
name the replacement. `.value` stayed as a deprecated property until PR 5 removed it (§4.8, §7.1).

**Decision 21 — Scaling a measure by a factor with parameters.**
Decided: allowed under the admissibility convention: the factor is non-negative for every admissible parameter
value. A negative number raises `ValueError` (§4.9). Carried out by the first handler PR (`scale`) and the
type-split PR (the check on `Measure`).

**Decision 22 — Geometric sampling inside the loop body, for the product form.**
Decided: part of the product-form PR, not a later issue. The class and its justification: `x := geometric(q)`
with a rational `0 < q < 1` maps `P / D` to `P|_{X=1} / D` when `D`'s factor for `x` is `1 − (1−q)·X` with
period 1; otherwise the backend declines with the reason, naming both factors (§4.6). Tests cover generic members
of the class and the declines. This is the one place where v0.7.0 may change results: the proof of the
product-form PR allows golden differences only as strengthened results (a loop that gets bounds where it was
`unknown`), each listed one by one, and every other golden difference blocks the merge (§7.1).

**Decision 23 — The naming rules.**
Decided: rules are named `<result>_by_<property of the candidate>` and only check a given candidate; candidate
generators are named after how they search, and the candidate's type says what they produce; strategies are named
after their concrete method, and their group in the CLI and the GUI is the result they guarantee. Names must be
understandable to developers who are not experts in programming languages or verification; the names of
mathematicians (Kleene, Park, Kozen) appear only in docstrings. "Occupation time" replaces "EVT" and "expected
visiting times" everywhere: code, CLI, GUI, docs and messages (§6.1). The first naming PR writes the rules into
`architecture.md` and `CLAUDE.md`; both naming PRs carry them out.

**Decision 24 — The names of the rules.**
Decided: `kleene` → `lower_bound_by_iteration`, `lower_induction` → `lower_bound_by_finite_subinvariant`, `park` →
`upper_bound_by_superinvariant`, `park_program` → `upper_bound_by_second_order_superinvariant` (§6.2; first
decided as `upper_bound_by_superinvariant_program`, changed by decision 30). Carried out by the first naming PR.

**Decision 25 — The exact fixed point is no rule of its own.**
Decided: `exact_fixed_point` is dissolved, without a combinator class. The strategy applies
`upper_bound_by_superinvariant` and `lower_bound_by_finite_subinvariant` to the same candidate and puts both
bounds into the result that exists today (`LoopOutcome` with `Guarantee.upper` and the `UpperTrack`, and
`Interval(lower, upper)` for queries); equal bounds are exact (§6.2). Found with it: `QueryBound` in
`bounds/sandwich.py` duplicates `analysis.values.Interval`; the two are unified (Appendix A, rule PR 3b). Carried
out by the first naming PR, which shows that no result changes (§7.3).

**Decision 26 — Operators and roles.**
Decided: Ψ (`evt_operator`) → `occupation_time_step`; Φ (`transformer`, `cav_phi`) → `second_order_step`, with
Kozen named in the docstring; `loop_step` gets a new name (`step_where_guard_holds`, decision 30). `Verdict` stays,
with `Proven`, `Refuted` and `Undecided`. `Source` → `CandidateGenerator`; `Preset` → `LoopStrategy`, into which
today's registration class `LoopStrategy` and its texts merge. The generator of `evt_synthesis` becomes
`RationalFunctionEnumeration`, the linear program with egcalc of `evt_sandwich` becomes `LinearProgramSearch`
(§6.3, §6.4). Carried out by the first naming PR (operators) and the second (roles and generators);
`LinearProgramSearch` comes with rule PR 3b.

**Decision 27 — The strategies and their groups.**
Decided: the groups are Upper bound, Lower bound, Two-sided bound and Exact; "Exact" stays empty for now, and the
invariant strategies are upper bounds that become exact only with proven finite mass, which their texts say;
`auto` has no group. The strategies are renamed as in §6.5: `unroll` and `mass_threshold` merge into `iterate`
(at most N iterations, optionally stopping at a mass threshold), `ai_invariant` splits by its form into
`ask-language-model-for-superinvariant` and `ask-language-model-for-subinvariant`, and `evt_iterate` is no
strategy but an exploration mode, listed apart. Old names fail (decided: no deprecation period, §7.1, §7.3).
Carried out by the second naming PR.

**Decision 28 — Superinvariants from a language model.**
Decided: in v0.7.0 `ask-language-model-for-superinvariant` checks the equation `I = Ψ(I)`, as `ai_invariant` does
today; accepting real superinvariants `Ψ(I) ⪯ I` comes in v0.8.0 (§7.4; the issue is opened separately). Old
decisions fail as unknown strategies (no aliases, §7.3); the release notes say how `ai_invariant` splits and
`unroll` and `mass_threshold` merge into `iterate`.

**Decision 29 — The other terms.**
Decided: `explicit` → `WeightTable` (decision 13); `ClosedForm` disappears with the rules PR; `MassKnowledge`
(decision 3); kept: series identity, scope kind and `body_allows`, monus, product form and `D`, engine (SymPy,
GiNaC, FLINT), representation and backend (§6.6).

**Decision 30 — The names proposed after the naming round.**
Decided: the proposals one by one, as follows.

- `loop_step` → `step_where_guard_holds`: it takes the states for which the loop guard holds, runs the body once and
  splits the result into "guard still holds" and "exits". Its docstring states the relation to
  `occupation_time_step`: `n` applications of `occupation_time_step` from 0 are the sum of the first `n` states that
  `step_where_guard_holds` produces (§6.3).
- The exploration mode is `explore-occupation-times`; the generators are `UserInput`, `LanguageModelQuery` and
  `RationalFunctionFit` (§6.4, §6.5).
- The candidate kinds are a Python `Enum` with uppercase members and lowercase values:
  `SUPERINVARIANT = "superinvariant"`, `FINITE_SUBINVARIANT = "finite_subinvariant"` and
  `SECOND_ORDER_SUPERINVARIANT = "second_order_superinvariant"`. The proposal with "program" was changed: the
  candidate is a function from measures to measures (a transformer); a program is only one notation for it, and
  another calculus with another syntax may come later. Accordingly the rule `upper_bound_by_superinvariant_program`
  is renamed `upper_bound_by_second_order_superinvariant` everywhere. The strategy `check-program-equivalence` keeps
  its name, because it names its concrete method: checking program equivalence.
- One module per rule, named after the rule; the second-order variant lives in the module of the generating-function
  one (§6.2).
- The group keys are `upper_bound`, `lower_bound`, `two_sided_bound` and `exact`, and `other` for extensions (§6.5).
- Obligation labels are written out: `equal(I, occupation_time_step(I))`, `non_negative(I)`, `finite_mass(I)`, …
  (§6.3).
- CLI commands were named like their strategies (`linear_program_search`, `check_finite_occupation_subinvariant`;
  `invariant_synthesis` stayed); decision 34 replaced this: the commands are single words, those two are removed,
  and the old names are unknown commands (§7.3).
- `mass_threshold` decisions without a cap become `iterate` with `iterations=unlimited` and their threshold (in the
  release notes; the old decision itself fails); the interactive menu is numbered by group (§7.3).

Carried out by the first naming PR (rules, modules, operators, labels) and the second (candidate kinds, generators,
groups, exploration mode, CLI commands; the aliases it planned were dropped, §7.1).

**Decision 31 — Short forms on the command line.**
Decided: every strategy and every CLI command also gets an official short form for typing on the command line; the
long names stay for the GUI, the docs and the JSON output. A short form is derived from the long name by one stated
rule, is unique, and clashes with no command or strategy; it is accepted everywhere a strategy name is
accepted (`--loop 0=lps`, `--decisions`) and as a command (`prodigy lps …`), and `prodigy loop_strategies` lists it.
Click's shell tab completion is enabled and documented. The rule, its exceptions and the table are decision 32;
the short-form PR carries them out (§7.1, §7.3). Changed by decision 34: the commands are single words and have no
short forms; the strategies keep theirs, listed by `prodigy strategies`.

**Decision 32 — The short-form rule, its exceptions and the table.**
Decided: the short form of a name of several words is the first letter of each word, in order; words are separated by
`_` or `-`. A name of one word is its own short form. If two names would get the same short form, the first word in
which they differ contributes, in both, the shortest prefix that tells them apart, at least three letters. Exceptions
are allowed only where the rule gives a form that is hard to remember or misleading, or none shorter than the name;
they are chosen by hand, listed in the table as exceptions, replace the rule's form (each name has exactly one short
form), and are checked for clashes like the others. A short form, once official, never changes: a strategy or command
added later whose short form would clash takes the longer form itself, and the registry refuses a short form that
equals any name, short form or alias.

| Long name | Kind | Short form | From |
|---|---|---|---|
| `auto` | strategy | `auto` | rule |
| `check-program-equivalence` | strategy | `cpe` | rule |
| `check-occupation-invariant` | strategy | `coi` | rule |
| `rational-function-enumeration` | strategy | `rfe` | rule |
| `ask-language-model-for-superinvariant` | strategy | `ai-sup` | exception; the rule gives `almfsup` |
| `ask-language-model-for-subinvariant` | strategy | `ai-sub` | exception; the rule gives `almfsub` |
| `iterate` | strategy | `iter` | exception; the rule gives `iterate` |
| `check-finite-occupation-subinvariant` | strategy | `cfos` | rule |
| `linear-program-search` | strategy | `lps` | rule |
| `explore-occupation-times` | exploration mode | `eot` | rule |

The forms are unique and clash with none of the long names, the old strategy names (`invariant`, `evt_invariant`,
`evt_synthesis`, `ai_invariant`, `unroll`, `mass_threshold`, `evt_subinvariant`, `evt_sandwich`, `evt_iterate`) or
the old commands (`evt_lower_bound`, `evt_sandwich`). The five exceptions were checked against all of these and
against the forms of the rule: the nearest names, `evt_iterate`, `evt_synthesis`, `ai_invariant` and
`print-strategies`, are different strings, and names are matched exactly, never by prefix. The rule's forms that the
exceptions replace (`almfsup`, `almfsub`, `ls`, `is`) are not accepted. A command and the strategy it runs share one
short form. Carried out by the short-form PR (§7.1, §7.3). Changed by decision 34: the names are hyphenated (the
rule splits words at `-`), the command rows (`analyze`, `check_equality` `ce`, `independent_vars` `iv`,
`invariant_synthesis` `synth`, `loop_strategies` `strategies`, `main`, `outline`, the three `print-…` commands,
`web`) are gone with the command short forms, and so are the commands `check_finite_occupation_subinvariant` and
`linear_program_search`; the table above is the one that holds.

**Decision 33 — No deprecation period for the renames (7 December 2026).**
Decided: v0.7.0 ships without deprecated aliases or forwarding for its renames. An old name, strategy name, command,
option or module path simply fails with the usual error (`ImportError`, `AttributeError`, "Unknown loop strategy …
Known strategies: …", an unknown command or option); the release notes list old → new in one table. This replaces
"old names stay as deprecated aliases until v0.8.0" in decisions 2, 11, 20, 27 and 30 and in §7; PR 5 removed the
forwarding that PRs 3 and 4 had added. Not affected: the `.pgcl` format (#432, #433) and the deprecated `Distribution`
interface (PR 11, PR 15), which are structural changes, not renames. Decision 34 follows the same rule: its
renames have no aliases either.

**Decision 34 — Hyphenated names and one-word commands (8 December 2026).**
Decided: user-visible names avoid compound words; where a name needs several words, they are separated by `-`, never
`_`. Python identifiers (functions, classes, modules) keep `_`.
- The commands are single words: `check_equality` → `compare`, `independent_vars` → `independence`,
  `invariant_synthesis` → `synthesize`, `loop_strategies` → `strategies`, and `print-strategies`,
  `print-template-heuristics`, `print-pos-heuristics` → one command `heuristics` with three sections (also
  `--json`). `main`, `analyze`, `outline` and `web` stay. The commands `linear_program_search` and
  `check_finite_occupation_subinvariant` are removed: `prodigy analyze --loop 0=lps` and
  `--loop 0=cfos:subinvariant=…` run their strategies. Commands have no short forms (decisions 31 and 32 change
  accordingly).
- The global option `--strategy` becomes `--heuristic` of `synthesize`, together with `--template-heuristic` and
  `--positivity-rule`. As implemented: rational function enumeration reads these settings wherever it runs, so the
  three options are options of every command that may run it (`synthesize`, `analyze`, `main`, `compare`).
- The strategy and exploration-mode names and the multi-word decision parameters are hyphenated:
  `check-program-equivalence`, `check-occupation-invariant`, `rational-function-enumeration`,
  `ask-language-model-for-superinvariant`, `ask-language-model-for-subinvariant`,
  `check-finite-occupation-subinvariant`, `linear-program-search`, `explore-occupation-times`; the parameters
  `max-degree`, `time-limit`, `template-time-limit`, `invariant-file`. This covers the registry, `--loop` and
  `--decisions`, loop records, JSON output, certificates (`type`), `/api/meta`, the GUI and its requests and saved
  setups, the catalog, the golden case sets (`iterate-threshold` too) and the docs. The short forms stay as in the
  table of decision 32.
- No aliases (decision 33): an old command, option, strategy or parameter name fails with the usual error; a GUI
  setup saved with an old strategy name uses the default strategy and says so. The release notes list old → new.
- This settles items 13 and 14 of Appendix A.

Carried out by the short-form PR (§7.1 row 6, §7.3).

### 8.2 Open questions

None: the design is complete. Every question of the earlier versions and every name, the short forms included, is
decided (§8.1). Work after v0.7.0 is listed in §7.4, and problems found outside the design's scope are listed in
Appendix A, each with the PR that addresses it or as an issue to open.

### 8.3 Risks

- **Golden noise.** The comparison is byte for byte. The wrapper, the shape defaults and the printing of results
  must not change a single printed form, so the defaults call today's hooks in today's order; faster forms are
  separate PRs. The results PR (7b) is a reviewed exception: it changes every printed result to `.ppy` syntax
  (decision 19, revised), and golden checks each difference for the same value. The product-form PR is the one
  exception, and a narrow one: each of its golden differences must be a loop that now gets bounds where it was
  `unknown`, listed in the PR; any other difference blocks the merge (decision 22). The two naming PRs are the
  other exception: golden compares after applying their rename map, so a difference the map does not explain
  blocks the merge.
- **Scope.** Fifteen PRs is much for one release. Each is mergeable alone and behaviour-preserving (the naming PRs
  change only names, the product-form PR may only strengthen results); the results PR and the short-form PR can move
  to v0.8.0; the rest is on the path to rule PR 3b, which is now the fourteenth PR instead of the seventh — the price
  of types and names first.
- **Breaking changes in v0.7.0.** The alias `GeneratingFunction`, the verdict constructors, `<=` and `<` (now
  verdicts) and `==` (now structural) change for external callers. All but one fail loudly (`ImportError`,
  `AttributeError`, `TypeError` from `__bool__`). `==` returns `False` where it used to return a proof-backed
  `True` for two different forms of one function; the release notes name `is_equal`.
- **Visible names.** Scripts that read strategy or rule names, obligation labels or the words of messages from
  the JSON output see the new names from the naming PRs on; old names and old decisions fail with the usual error
  (no aliases, decision 33). The release notes list old → new (§7.3).
- **Short forms.** They are a second set of names to keep unique. The registry refuses a clash, and a test checks
  every short form against the rule and the listed exceptions, so a new strategy or command cannot take one that
  exists, and a new exception needs a decision.
- **One set of names.** The renames have no deprecation period (decision 33): old names fail at once, so external
  callers must switch with v0.7.0; the release notes list old → new, and the leftover search of each PR keeps the
  code, tests and docs on the new names.
- **Proofs are not tokens.** Python cannot stop a module from fabricating a proven verdict; the allowlist test for
  `GFMeasure.of` and for proofs of non-negativity, and review, are the guard.
- **External users.** `isinstance(x, Distribution)` stays true for generating functions until v0.8.0; the removals
  in v0.8.0 (the `Distribution` interface) are announced by `DeprecationWarning`s from the type and cleanup PRs on
  (PRs 11 and 15; text operands were removed in PR 8); the renames of v0.7.0 do not warn, they fail (decision 33).
- **Generic dispatch cost for the linear program.** The handlers do more per statement than egcalc's interpreter
  (checks, messages, frames); the one-pass run and the measures of decision 17 address it, and the product-form
  PR measures it.
- **One pass with more ring variables.** The unknowns become variables of FLINT's polynomial ring. The arithmetic
  runs in C, but per-term work in Python (restricting by a guard, eliminating with rates) walks more terms. The
  product-form PR measures one pass against one run per unknown and keeps the faster one, inside the generic
  path.

---

## Appendix A. Found while reading, not fixed here

Each exists on `main`; none is changed by this design task. The PR that addresses it is named.

1. `architecture.md` says no second representation is planned; #572 plans the product form (cleanup PR).
2. The deprecated aliases `GeneratingFunction`, `FPS`, `ProdigyPGF` emit no `DeprecationWarning` (the alias-removal
   PR removes the first; the others are removed without forwarding, decision 33).
3. `bounds/explicit.py` defines `Measure = Dict[State, Any]`, a clash with the new interface (type-split PR:
   `WeightTable`).
4. mypy does not set `strict_equality`; `decide_equal(...) is True` patterns are unchecked (verdict PR).
5. `Candidate.value` is typed `Any` (type-split PR).
6. `GeneratingFunctionSettings` names the SymPy engine's settings with the name of the abstract type (rename PR:
   `SympySettings`).
7. `LOOP_FREE_BODY` is used only by `lower_induction`. `park` computes Ψ(I) before it proves `I ⪰ 0`
   (`evt_operator`, then `nonneg(I)`), so for a body with a loop the inner loop's strategy runs on a candidate
   whose sign is unproven; the conclusion is sound because it needs `I ⪰ 0` and `body_allows`, but no type says
   so (decision 15). Worth a look whether every inner-loop strategy states its guarantee for that case.
8. `==` means different things per engine: proof-backed equality by cancellation on SymPy (`provably_equal`),
   a structural comparison on GiNaC, which also parses a string operand (`GinacPGF.__eq__`). Both satisfy the
   documented contract ("True must be backed by a proof"), but one comparison can give different answers on the
   two engines. The classes define `__eq__` without `__hash__`, so they cannot be dict keys or set members
   (verdict PR: structural `==` with a hash on both engines).
9. `QueryBound` (`bounds/sandwich.py`) duplicates `analysis.values.Interval`: both hold the proven interval of a
   query value (rule PR 3b unifies them, the JSON output unchanged; decision 25).
10. *(Fixed in the first naming PR.)* `_SOUND_BODIES` allows `lower_induction` an under-approximated body (`LOWER`), which would be unsound for its
    residual: an under-approximated Ψ' ⪯ Ψ keeps `ν ⪯ Ψ(ν)`, but `mass(Ψ'(ν)) − mass(ν)` underestimates the
    missing mass. The entry is unused today, because the rule requires a loop-free body (first naming PR: only an
    exactly analysed body).
11. *(Fixed in the first naming PR.)* The check of #393 (`exit_part_converges`) is made only by `exact_fixed_point`, not by `park`; harmless today,
    because no strategy calls `park` (only `park_program`), but rule PR 3b will (first naming PR: the upper rule
    takes the check over).
12. *(Fixed in the first naming PR, except the help of `evt_lower_bound`, a CLI text of the second.)* Ψ is
    written `Phi` in `lower_induction.py` (the label `leq(nu, Phi(nu))`), in `bounds/synthesis.py` and in the
    help of `evt_lower_bound`, while Φ is the second-order step elsewhere (first naming PR: labels and texts use
    the operator names).
13. The command names mix separators: `print-strategies`, `print-pos-heuristics` and `print-template-heuristics` are
    spelt with dashes (Click derives them from the function names), the other commands of several words with
    underscores (`check_equality`, `loop_strategies`, …). Settled by decision 34: the commands are single words.
14. The global option `--strategy` and the command `print-strategies` concern the synthesis strategies of invariant
    synthesis (`SynthesisStrategies`), not the loop strategies, and the help of `--strategy` still says "EVT
    invariant synthesis" (the second naming PR renames the help text). With the short form `strategies` for
    `loop_strategies`, the two listings are easier to confuse. Settled by decision 34: `--heuristic` of the commands
    that may run the synthesis, `prodigy heuristics` and `prodigy strategies`.

## Appendix B. What was read

`prodigy/distribution`: `distribution.py`, `values.py`, `errors.py`, `engine_text.py`, `__init__.py`,
`generating_function.py`, `fast_generating_function.py`, `pgf/hooks.py`, `pgf/base.py`, `pgf/filtering.py`,
`pgf/updating.py`, `pgf/pgf.py`, `pgf/sympy/engine.py`, `pgf/ginac/engine.py`, the re-export modules,
`pgf/rules/obligations.py`, `product_form.py`, `finite_measure.py`, `equality.py`, `coefficient_signs.py`,
`unit_polydisc.py`, `convergence.py`, `value_at_one.py`, `roots_of_unity.py`, `kernel/rational.py`.
`prodigy/analysis`: every instruction handler, `analyzer.py`, `context.py`, `config.py`, `values.py`,
`result.py`, `session.py`, `upper_track.py`, `loops/presets.py`, `loops/rules/*`, `loops/exploration.py`,
`loops/witness.py`, `loops/invariants/second_order.py`, `park.py`, `exact/invariant_verification.py`,
`exact/invariant_synthesis.py`, `exact/series_identity.py`, `bounds/egcalc.py`, `synthesis.py`, `sandwich.py`,
`explicit.py`, `problem.py`, `fragment.py`, `subinvariant.py`, `parameters.py`, `strategies.py`,
`nested_inference/queries.py`. `prodigy/language`: `fragments.py`, `ast/expressions.py`, `engine_text.py`,
`expression_allowlist.py`, `ppy_printer.py`. `prodigy/pgcl/__init__.py`, `tests/test_layering.py`,
`tests/distribution/test_module_layout.py`, `tests/conftest.py`, `mypy.ini`, `pyproject.toml`,
`benchmarks/golden.py`, `docs/source/architecture.md`, `loop-rules.md`, `language-design.md`; the value fields of
the stored outputs of six earlier golden runs; issues #559, #569, #570, #571, #572 and the open v0.7.0
milestone; arXiv:2612.02006 through #559.

For the naming round (read, or searched for the old names): `prodigy/analysis/loops/` `api.py`, `registry.py`,
`builtin.py`, `auto.py`, `unrolling.py`, `ai.py`, `exploration.py`, `invariants/exact/strategies.py`,
`invariants/bounds/strategies.py`, `sandwich.py`, and `rules/` `common.py`, `operators.py`, `kleene.py`, `park.py`,
`lower_induction.py`, `exact_fixed_point.py`; `prodigy/analysis/decisions.py`; `prodigy/cli/` `proofs.py`,
`common.py`, `output.py`, `commands.py`, `group.py` and the command list of `prodigy --help`; `prodigy/web/`
`app.py`, `compare.py`, `requests.py`, `examples.py` and `static/app/` (`setup.js`, `panels.js`, `store.js`,
`mode-setup.js`, `app-state.js`, `main.js`, `compare-mode.js`, `components/checks-lens.js`,
`components/evt-exploration.js`); `prodigy/examples/` `schema.py`, `legacy.py`, `model.py`;
`benchmarks/golden_cases.py`, `golden_runner.py`; the `decisions` of `pgfexamples/**/*.toml`;
`tests/analysis/test_session.py`; and the counts of EVT and visiting-time mentions per area in §7.3.
