# Design: a Python-like surface syntax (`.ppy`)

Status: **implemented** ([#105](https://github.com/LKlinke/Prodigy/issues/105) design,
[#106](https://github.com/LKlinke/Prodigy/issues/106) implementation). `.ppy` is the syntax of
new programs and of the examples in `pgfexamples/`, which were converted with `prodigy convert`;
`.pgcl` was removed in v0.6.0. The language is described in {doc}`language`; this page keeps
the reasons for the design. Grammar, parser and pretty printer: `prodigy/language/ppy_grammar.py`,
`prodigy/language/ppy_parser.py`, `prodigy/language/ppy_printer.py`. The CLI (see {doc}`cli`) and the GUI
(see {doc}`gui`) read `.ppy`, and results and messages write expressions in `.ppy`. Nested inference (`infer`, `sample`, see below) is analysed since
[#104](https://github.com/LKlinke/Prodigy/issues/104).

## Goals

- Programs that read like Python, but keep curly-brace blocks and semicolons.
- Both syntaxes produce **the same AST**. The type checker, the compiler and the analysis do not
  change, except for the new constructs listed below.
- `.pgcl` kept working until it was deprecated in v0.5.0 and removed in v0.6.0 (#432, #433); a
  converter (`prodigy convert`, also removed in v0.6.0) translated `.pgcl` into `.ppy`.
- The syntax can express everything. The analysis may still answer "not implemented" for cases it
  cannot compute exactly yet. Such cases end with a clear error, never with a wrong result.

## Overview

| Construct | `.pgcl` (removed in v0.6.0) | `.ppy` |
|---|---|---|
| Blocks | `{ … }` | `{ … }`, unchanged |
| Comments | `# …`, `// …` | `# …` to the end of the line, `/* … */` (not nested, may span lines) |
| Assignment | `x := e` | `x = e` |
| Equality | `x = e` | `x == e` |
| Boolean operators | `&`, `\|\|`, `not` | `and`, `or`, `not`; also `&&`, `\|\|`, `!` |
| Power | `x^2` | `x ** 2` |
| Division | `/` (rational) | `/` (rational), `//` (floor division, new) |
| Declaration | `nat x;` at the start | `x: nat;`, anywhere, block-scoped |
| Several variables | `nat x; nat y;` | `x, y: nat;` |
| Initial value | assignment after the declarations | `x: nat = 0;` |
| Bounds | `nat x [0, 10];` | `x: nat[0, 10];` |
| Parameters | `rparam p; nparam n;` | `param p: real; param n: nat;` |
| Constants | `const N := 10;` | `const N: nat = 10;` |
| `if` | `if (g) {…} else {…}`, `else` required | `else` optional, `else if` allowed |
| Binary choice | `{A} [p] {B}` | `{A} [p] {B}`, kept as shorthand |
| Choice with several branches | nested `{A} [p] {{B} [q] {C}}` | `switch` on a sampled variable |
| Categorical distribution | `x := 1 : 1/6 + 2 : 1/3 + 5 : 1/2` | `x = categorical({1: 1/6, 2: 1/3, 5: 1/2})` |
| Functions | `fun f := { nat a; … return e; }` | `def f(a: nat) -> nat { … return e; }` |
| Calls | `f(2)`, `f(a := 2)` | `f(2)`, `f(a = 2)` |
| Nested inference | `d := infer { f(2) }`, `x := sample { d }` | `d = infer(f, 2)`, `x = sample(d)` |
| Queries | `?Pr[…]`, `?Ex[…]`, `?Var[…]`, `?Cov[…, …]`, `!Print`, `!Plot[…]`, `?Opt[…]` | `query Pr[…]`, `query Ex[…]`, `query Var[…]`, `query Cov[…, …]`, `print`, `plot(…)`, `optimize(…)` |

`skip`, `abort`, `while`, `loop(n)`, `observe(g)` and the built-in distributions (`unif`,
`geometric`, `poisson`, `binomial`, `bernoulli`, `iid`, …) stay as they are. `tick(e)` and Iverson
brackets `[g]` are not part of either syntax; Prodigy's analysis never supported them. Comments start with `#` and run to the end of the line, or are enclosed in `/* … */` (not
nested; they may span lines and stand inside expressions). `//` is floor division in `.ppy`, so it
no longer starts a comment.

## Decisions in detail

### Blocks and statements

Curly braces delimit blocks, and semicolons end statements, as today. Indentation carries no
meaning. This keeps error messages, pasting into the editor and one-line expressions (invariants,
answers of language models) simple.

### Operators

`=` assigns, `==` compares. Boolean operators are accepted in both spellings: `and`/`or`/`not` and
`&&`/`||`/`!`. The canonical spelling, used by the converter and the pretty printer, is
`and`/`or`/`not`. `!` binds like `not`, as in Python weaker than the comparisons: `!x == y` means
`!(x == y)`. Comparisons do not chain; `a < b < c` is a syntax error.

`/` is rational division, as in Python. In guards, `x/2 <= 1` means `x <= 2`. An assignment to a
`nat` variable requires a natural result and is rejected otherwise; it never rounds (see the
section "Division" in {ref}`semantics_notes`). `//` is floor division, as in Python (`7 // 2 == 3`). It
rounds the same way in guards and in assignments. As an update of a generating function it is
computed exactly via the residue classes modulo the divisor, as for `x % q`. Accepted by the type checker: `e // q` for natural `e` and `q` (a literal divisor 0 is rejected).
Implemented: a positive natural constant `q`, exact if `e` has a finite marginal
or the generating function is rational in it; other cases end with an error.

### Subtraction

`-` on `nat` is truncated subtraction (monus): `a - b = max(a - b, 0)`. This is not a new
definition. The semantics of pGCL with generating functions defines only the decrement `x--` on the
natural numbers, as monus (`0-- = 0`). `a - b` is `b` iterations of `a--`, with `b` evaluated first
in the current state. By induction on `b`, this is `max(a - b, 0)`: for `b = 0` it is `a`, and
`max(a - b, 0)--` is `max(a - (b + 1), 0)`.

- Monus holds in every intermediate result: `(n - 7) + 7` is `7` for `n = 5`. No simplification
  runs before the subtraction is truncated.
- `a - (b + c) = (a - b) - c` holds (decrementing `b + c` times is decrementing `b` times and then
  `c` times). `a - b + b = a` holds only if `a ≥ b`; otherwise the left side is `b`.
- The same semantics holds in assignments, guards, `Pr[…]` and `Ex[…]` queries (also on `dist`
  values) and in the exact calculus of the lower-bound strategies. A guard or a query is evaluated
  like an assignment of the subtraction to a fresh variable, followed by the guard or the
  expected value of that variable, so all engines give the same value. A subtraction with `/`,
  with a constant that is not a natural number or with a parameter (e.g. in a probability
  `1 - p`) is rational subtraction.
- Computation: the distribution is split into the states with `a < b` (value `0`) and the others
  (the ordinary difference). This is exact whenever `a < b` can be filtered: always with a
  constant operand, and for two variables if one of them has a finite marginal or the difference is
  provably never negative. For two variables with infinite marginals (#243), the filter is
  rational if the generating function is a product of a rational function of each (e.g.
  independent variables); otherwise the residue method computes it for many rational generating
  functions, with a result that may be algebraic (a square root) and has no guarantee of staying
  rational. The other cases end with "not implemented" with the reason ("Guards" in
  {ref}`semantics_notes`).
- Infinite mass (#366): both methods are identities of formal power series, so they also apply to
  generating functions with infinite mass, e.g. the second-order distribution of the equivalence
  check or an uninitialised `n` in a guard `x < n`. The product method works over the field of
  rational functions in the other variables and never evaluates at 1. The residue method needs the
  generating function to be analytic near 0 only (its denominator is not 0 at 0): for small `x`
  and `y`, `F(x/s, y s)` is a Laurent series on an annulus around `|s| = 1`, and the roots of the
  kernel are classified at `x = y = 0`; with `R(0) = 1`, the principal square root is the formal
  square root of `R`. The branch proof on the closed unit polydisk is kept for infinite mass as
  well: results are later evaluated at points of modulus 1 (marginals, probabilities, expected
  values), and there the principal branch has to be the continuation of the series. A case split
  over the values of a variable still needs a finite marginal; other guards on generating
  functions with infinite mass keep the error "not a finite measure".
- Before, an assignment `x = a - b` was rejected unless the difference was provably never
  negative, and queries were evaluated differently on each engine (issue #220).

### Declarations and scope

```
x, y: nat;
z: nat[0, 10] = 3;
const N: nat = 10;
param p: real;
```

- Declarations may appear anywhere. A variable is visible from its declaration to the end of the
  enclosing block.
- A declaration without a value gives 0. A declaration inside a loop body is executed in every
  iteration, so the variable starts again from its initial value.
- **At the end of its block, a variable is marginalised out of the generating function.** This
  keeps generating functions small, and helper variables of a loop body do not appear in the loop's
  invariant. Variables needed at the end of the program are declared at the outermost level.
- Every variable must be declared. Nothing is assumed implicitly. Using a variable before its
  declaration is an error.
- At the top level, declarations before the first statement declare the program's inputs, as in
  `.pgcl`: without a value they start at 0 unless an input distribution is given. A declaration
  after the first statement always starts at 0 (or at its value).
- `const`, `param` and `def` are allowed at the top level only.
- A declaration inside a block may not hide another name (a variable of the program or function,
  a constant, a parameter or a variable of an enclosing block). The same name may be declared in
  blocks that do not contain each other, with the same type. Only `nat` and `bool` variables can be
  declared in a block.
- Implementation: the compiler lowers a declaration inside a block into an assignment of its
  initial value and an assignment `x = 0` at the end of the block (`prodigy.language.scope`). Setting
  `x` to 0 is the marginalisation (the generating function `G(x, …)` becomes `G(1, …)`), so the
  engines need nothing new, and outside its block the variable is always 0. Input values for it
  are ignored, and it is left out of the output distribution.

### Constants and parameters

- `const N: nat = 10;` is a known value. The compiler substitutes it everywhere: in expressions,
  `loop(N)`, bounds such as `nat[0, N]` and arguments such as `unif(1, N)`. It never appears in the
  generating function. The parser does it (`parse_program`, #593), so every consumer of a program
  (both engines, the checks, the trace, the results) sees the values; the declarations stay for the
  type checker and the printer. A constant's definition may use the constants declared before it
  and parameters; with a parameter it is a symbolic expression, substituted like any other.
- `param p: real;` is an unknown symbol. Prodigy computes with it symbolically, e.g. for template
  and parameter synthesis.
- A guard, observation or `Pr[…]` query whose condition contains a parameter (`x < p`, `p < 1/2`)
  is "not implemented": its truth in a state depends on the unknown value of the parameter (#361).

### Conditionals

```
if (x > 3) {
    y = 1;
} else if (x > 1) {
    y = 2;
}
```

`else` is optional; a missing `else` means `else { skip }`. `else if` chains are allowed.

### Probabilistic choice

A choice with several branches is written as sampling a variable and switching on it:

```
c: nat = categorical({1: 1/6, 2: 1/3, 3: 1/2});
switch (c) {
    case 1: { x = 0; }
    case 2, 3: { x = 1; }
    default: { x = 2; }
}
```

- Every `case` is a block of its own. There is no fall-through. Several values are listed with
  commas. `default` is optional.
- Semantically, each `case` filters on `c == k`, and the results of the branches are added. This is
  computed exactly with the existing operations.
- `switch` works on every variable, not only on sampled ones. It takes a variable, not an
  expression, because each `case` refers to it again.
- If `c` is declared in a block and not used after the `switch`, it is marginalised out at the end
  of the block (see "Declarations and scope"), so the extra variable costs nothing afterwards.
- `{A} [p] {B}` stays as shorthand for the binary case.

### Probabilities that depend on the state

The probability `p` of a choice `{A} [p] {B}` and the arguments of a built-in distribution
(`bernoulli(p)`, `geometric(p)`, `binomial(n, p)`, `unif(a, b)`, …) may depend on program
variables, e.g. `{red = red + 1;} [red/(red + black)] {black = black + 1;}` or `x = bernoulli(1/k)`.
The parser and the type checker accept every such program.

- Semantics: in a state `σ`, the choice runs `A` with probability `p(σ)` and `B` with `1 − p(σ)`;
  sampling draws from the distribution with the arguments' values in `σ`. The program is well
  defined if `0 ≤ p(σ) ≤ 1` (an admissible argument, e.g. `0 < p ≤ 1` for `geometric`) in every
  state `σ` that is reached with positive probability.
- If the variables in `p` take finitely many values, the analysis computes the result exactly by a
  case split: it splits the distribution by these values, evaluates `p` in each part and checks it,
  and adds the results again. The semantics is linear, so the two branches of a choice run once,
  on the parts weighted with `p` and `1 − p`. An unrolled loop has finitely many values in each
  iteration, so iterating the loop (`iterate`) works, e.g. for Pólya urns.
- A value that is not a probability or not an admissible argument (also undefined, e.g. `1/k` for
  `k = 0`) in a state with positive probability ends with an error naming the state. Constant
  arguments are checked the same way, on every engine.
- If the variables take infinitely many values, the analysis is "not implemented" in general:
  multiplying the generating function by `p` as if it were a constant would be wrong. Strategies
  that reason about a whole loop (invariants, the occupation-time step) meet this case for a probability
  that depends on a variable the loop changes. The exception is a choice probability that is
  rational in one counter, see below.

#### Probabilities rational in a counter (operators)

A choice probability rational in one program variable `k` whose partial fractions are
`p(k) = α + Σ_i β_i/(k + a_i)`, with rational constants α, β_i and distinct natural numbers
`a_i ≥ 1` (e.g. `1/(k + 1)`, `k/(k + 1)`, `1/(k + 3)`, `2/((k + 1)(k + 2))`), is computed for
infinitely many values of `k` as an operator on the generating function (issue #323);
`x = bernoulli(p)` is the choice `{x = 1} [p] {x = 0}` and is computed the same way. Weighting
the coefficient `g_n` of `k^n` with `p(n)` is the operator `p(θ)` with the Euler operator
`θ = k·∂/∂k`, so the choice computes `A(p(θ) G) + B((1 − p)(θ) G)`. For `1/(k + a)`,

    p(θ) G = k^(−a) ∫_0^k t^(a−1) G(t) dt,

and `{k = k + 1;} [1/(k + 1)] {…}` turns `G` into `∫_0^k G`; several poles give the sum of such
terms. Whether `p` is a probability for every natural `k` is decided exactly (numerator and
denominator are polynomials: checked directly up to Cauchy's root bound, by the leading
coefficient beyond). Other shapes (a polynomial, a double pole) keep the "not implemented"
message.

- **The integration proposes, the derivative certifies.** An antiderivative `g` comes from a
  formula for sums of terms `k^n·exp(c·k)` (e.g. a Poisson distribution) or, for other integrands
  without parameters, from SymPy's `integrate` (e.g. a logarithm for a geometric `k`), on every
  engine (the computation runs on the SymPy form and is handed back to the engine). It counts
  only if `F = g − g(0)` passes three checks: `∂F/∂k` equals the integrand (exact cancellation),
  `F(0) = 0`, and `F` is analytic at the origin by construction (sums, products, `exp`, `log` of
  an argument positive at 0, denominators non-zero at 0). Then `F` is the power series
  `∫_0^k G`. Otherwise the choice ends with a "not implemented" message that names it.
- **The integration constant.** If `g + c = ∫_0^k G` for an antiderivative `g`, then `c = −g(0)`,
  because the integral from 0 vanishes at `k = 0`. So `g − g(0)` is the only candidate, and the
  check `F(0) = 0` checks this choice.
- **Occupation invariants.** A given occupation invariant (`check-occupation-invariant`, or a candidate of
  `ask-language-model-for-superinvariant`) is
  checked with the same operator. For an invariant `A·exp(c·k) + B` with polynomials `A`, `B`,
  the check needs only the formula, derivatives and evaluation at 0, never a symbolic
  integration. Non-negativity of the coefficients of such an invariant is decided: the
  coefficient of `k^m` is `c^m/m!·r(m)` for a polynomial `r`, so finitely many coefficients are
  checked directly and the rest by the sign of `r` beyond Cauchy's root bound. Such an invariant
  is entire, so its series converges everywhere and its mass is its value at 1.
- **Logarithmic invariants** `P + Q·log(1 − c·k)` (P, Q polynomials in the other variables with
  Laurent polynomials in `k` as coefficients, `0 < c ≤ 1`) arise from rational inputs, e.g. the
  Pólya urn `yule_simon_urn.ppy`. The coefficient of `k^m` is a rational function of `m` beyond
  the polynomial part, so non-negativity is decided the same way; the series converges on the open
  unit polydisc, and the mass is finite iff `c < 1` or `Q(1) = 0` (then it is `P(1)`). The urn's
  invariant has infinite mass (infinitely many expected iterations), so the result is an upper
  bound, which equals the exact values.
- A product of factors over disjoint variables (e.g. `exp(k/2)·… / (2 − j)`) is decided factor by
  factor. Other non-rational invariants, and coefficients that depend on parameters, are not
  decided and give `unknown`.
- The closed form of a branch weighted with `1/(k + a)` has a removable singularity at `k = 0`;
  the engines take the series there, and a substitution of `k = 0` gives an undefined value (an
  error), never a wrong number.
- Example: `pgfexamples/coins/poisson_from_coins_choice.ppy` draws a
  geometric number and accepts it with probability 1/k!, through choices with probability
  `1/(k + 1)`. With the occupation invariant `ok*exp(k/2)*(1 + stop/2) + (k/2 - 1)*exp(k/2) + 1` the
  result is exact on all engines: Poisson(1/2), `exp((k − 1)/2)`, after conditioning.

#### A uniform value below a variable bound

`x = unif(0, n)` with a program variable `n` that takes infinitely many values (issue #385) uses
the same operator. Let `G` be the generating function before the assignment, with `x`
marginalised. A term `n^k` must become `n^k (1 + x + … + x^k)/(k + 1)`:

- appending the geometric sum is the substitution `H = (G(n) − x·G(n·x))/(1 − x)`;
- the weight `1/(k + 1)` is the operator `1/(θ + 1)` in `n`, i.e. `(1/n) ∫_0^n H(t) dt`. Since
  `∫_0^n x·G(t·x) dt = I(n·x)` for `I = ∫_0^n G`, the result is
  `(I(n) − I(n·x)) / (n (1 − x))`, and only `I` has to be integrated. `I` is proposed and
  certified as above; in addition the derivative of `n·F` in `n` is checked to be `H`, and
  `n·F` vanishes at `n = 0`, so the division by `n` is exact (`unif(0, 0)` is `x = 0`).

For a geometric `n`, `G = 1/(2 − n)`, the result is `log((2 − n·x)/(2 − n)) / (n (1 − x))`
(`pgfexamples/control_flow/uniform_geometric_bound.ppy`). The closed form has removable
singularities at `n = 0` and `x = 1`; SymPy takes the value there, GiNaC cancels
them only for rational functions and otherwise ends with a division by zero (an error, never a
wrong number). Other bounds that take infinitely many values (`unif(a, n)` with `a ≠ 0`,
`unif(0, n + 1)`, `n = unif(0, n)`) and integrals that are not certified (e.g. with parameters)
are "not implemented".

#### The ratio of two variables

A choice `{A} [x/n] {B}` with two program variables `x` and `n` that take infinitely many values
(issue #237) weights the coefficient of `x^a n^b` with `a/b`. With `θ_x = x·∂/∂x` this is `θ_x`
followed by `1/θ_n`: the branch `A` gets `L = ∫_0^n (θ_x G)(t)/t dt`, the branch `B` gets `G − L`.

- `L` is defined only if `G` has no terms `n^0` (no division by zero), and `x/n` is a probability
  only if `x ≤ n`. As for finitely many values, a reachable state with `n = 0` or `x > n` is an error
  of the whole program, not a partial result (no error mass). Prodigy splits off the part `G_B` of `G`
  on `B = {n = 0} ∪ {x > n}` with the comparison filters, which work on formal power series of
  infinite mass as well, and decides by the coefficients of the series, never by a mass:
  - `G_B` is provably the zero series (e.g. after the guard `n > 0 and x < n`): the choice is well
    formed and the operator is applied;
  - `G_B` has a coefficient that is a non-zero number: an error with that state as the witness, worded
    as for finitely many values ("x / n is 2 in the state n = 1, x = 2, which has probability 1/16" or
    "is undefined in the state n = 0, x = 0, …: 0 / 0 has no value"). The witness is searched over the
    values of `x` and `n` by total degree, each extended by values of the other variables with a
    non-zero coefficient. In the second-order generating function of an equivalence check (infinite
    mass) "reachable" means a non-zero coefficient; the probability of the state is shown only if it
    is a finite number;
  - neither (the comparison is not implemented on `G`, or `G_B` is not shown to be zero and no
    witness is found): "not implemented", saying what Prodigy could not decide.
- `L` is proposed and certified as above: `∂L/∂n = (θ_x G)/n`, `L(0) = 0` and `L` analytic at the
  origin. Besides SymPy's `integrate`, a rational integrand is integrated by its partial fractions
  in `n` (also with parameters, as in the second-order generating functions of an equivalence
  check); a logarithm `log(1 + z)/z` with a monomial `z` counts as analytic.

The gambler's ruin loop `while (x > 0 and x < n) { {x = x − 1} [1/2] {x = x + 1} }` is proven
equal to `if (n > 0 and x < n) { {x = n} [x/n] {x = 0} }` for every input
(`pgfexamples/random_walk/gamblers_ruin.ppy`); with the branches swapped the check finds the
counterexample `x = 0, n = 1`. `[a·x/n]` and `[(x + c)/(n + d)]` are "not implemented".

- Parameters in `p` stay symbolic, as in a constant choice; the range of a probability with
  parameters is not checked.

### Draws inside expressions

A draw (a built-in distribution, a function call, `categorical`, `sample(d)`) may stand inside the
right-hand side of an assignment, e.g. `x = geometric(1/2) + 1` or `x = bernoulli(1/2) * y`.

- Semantics: every occurrence draws independently, in the state before the assignment; then the
  expression is evaluated with the drawn values. `geometric(1/2) + geometric(1/2)` is the sum of
  two independent draws, not twice one draw.
- Analysis: each draw is assigned to a fresh helper variable first (from left to right, a draw
  inside an argument before the draw it belongs to), then the expression is assigned with the
  helpers in its place, and the helpers are marginalised (`prodigy.language.draws`). This uses only
  the existing operations, so it is exact wherever the single draws are, on every engine.
  `sample_pgf(G, x)` inside an expression reads `G` in the helper instead of `x`.
- A draw inside a guard of `if` or `while`, an observation or a query has no variable to draw into
  (for `while`, it would be drawn anew before each test of the guard). This is not implemented
  and ends with a message that names the draw.

### Categorical distribution

- Main form: `categorical({v1: p1, v2: p2, …})`, pairs of value and probability as in a Python
  dict.
- Short form: `categorical(p0, p1, …, pn)` for the values `0, 1, …, n`.
- The values are expressions, evaluated in the current state (`categorical({x: 1/2, x + 1: 1/2})`).
  `x = categorical({v1: p1, …})` is the choice between the assignments `x = v1`, … with the
  probabilities `p1`, …, the same as a nested probabilistic choice. For literal values the
  generating function is multiplied by `p1·x^v1 + …` after `x` is marginalised out.
- The probabilities must sum to 1. For literal probabilities the parser checks this. For now the
  probabilities must be literals; probabilities with parameters, which the analysis would have to
  check, are not implemented yet.

### Functions

```
def f(a: nat, b: nat) -> nat {
    s: nat = a + b;
    return s;
}

x = f(2, 3);
y = f(2, b = 3);
```

Arguments are passed by position, optionally by name. Named arguments come after the positional
ones.

### Nested inference

Status: **implemented** ([#104](https://github.com/LKlinke/Prodigy/issues/104); the encoding is
described in `prodigy/analysis/nested_inference/`, the language in {doc}`language`).

```
d: dist = infer(f, 10);
x = sample(d);
```

- `infer(f, args…)` takes a function and its arguments and gives the normalised output distribution
  of the call as a value of type `dist`. `sample(d)` draws independently from it.
- **Syntax and semantics are separate.** Every program whose semantics is well defined is a valid
  program: the parser and the type checker accept it. Whether the analysis can compute it is a
  separate question. If it cannot (yet), it ends with a clear "not implemented" message that names
  the construct, never with a wrong or approximate result.

#### Semantics

The semantics is defined for every valid program, whether the analysis can compute it or not.

- A value of type `dist` is a probability distribution on ℕ. With `dist` values, the state space is
  no longer countable, but it is measurable, so the semantics stays well defined.
- `infer(f, a)` in a state σ: let μ be the sub-distribution of the results of `f(a)` over the runs
  that terminate and pass every `observe`, and let Z = |μ| be its mass.
  - If Z > 0, the value is the conditional distribution μ / Z.
  - If Z = 0, the conditional distribution is undefined, and the run ends in an error state. The
    analysis reports this as an error, not as a violated observation.
- `sample(d)` draws a value from `d`, independently of all other draws. Several calls `sample(d)`
  give independent draws. `d2 = d` copies the distribution.
- `Pr[d == k]` and `Ex[d]` inside the program are expressions of type `real`. `Ex[d]` may be ∞.
  They may appear wherever a `real` expression is allowed, e.g. in guards: `if (Ex[d] > 3) { … }`.
- `dist` values may be passed to functions, `def g(d: dist) -> nat { … }`, and may be part of a
  loop's state, e.g. sequential updates `d = infer(update, d, obs)`.

#### What the analysis can compute

The semantics above is the specification. The table says which cases have an exact encoding with
generating functions. The other cases are valid programs that end with "not implemented".

| Case | Encoding | Exact |
|---|---|---|
| `d` does not depend on the state | closed-form PGF G_d(z) of the result; `x = sample(d)` marginalises `x` and multiplies by G_d(x), as `iid` does | yes, if the PGF of `f` is computable and Z > 0 is proven |
| copies and several draws from such a `d` | one factor G_d per draw | yes |
| `Pr[d == k]`, `Ex[d]` for such a `d` | a coefficient, or the derivative at 1: a number | yes |
| `d` depends on the state through arguments with finite support | case split over the values; each case as above | yes |
| `d` depends on the state, `f` has no `observe` and terminates almost surely (Z ≡ 1) | `sample(infer(f, a))` is a fresh call `f(a)` | yes, as function calls today |
| `d` depends on the state with infinite support, and Z depends on it | the joint distribution is Σₐ p(a)·μₐ/Z(a); dividing by Z(a) coefficient by coefficient is not an operation on the generating function | only special cases, e.g. Z(a) = c·rᵃ by the substitution a ↦ a/r; otherwise not implemented |
| `Pr`/`Ex` of a state-dependent `d` in guards or assignments | a filter by a non-linear predicate g(a) > c | not in general; possibly when {a : g(a) > c} is finite, cofinite or semilinear |
| `dist` values in a loop's state | a generating function cannot carry infinitely many different distributions as states | not in general; possibly when the family is indexed by a `nat` statistic, as for conjugate families, which can be encoded by the index |

The last three rows are research questions and get their own issues.

#### Decisions made in the implementation

The implementation follows the table. Where the design left a gap, it decided as follows.

- **Encoding.** A `dist` value is a *site*: the function and its arguments. The analysis numbers
  the sites it meets, and a `dist` variable is a natural number in the joint generating function,
  the number of its site (0 while it has no value). So a case split over `dist` values is a split
  over finitely many numbers, and copies and branches need nothing special. A state-dependent
  argument with infinitely many values (only allowed when Z ≡ 1) is kept in extra variables of the
  `dist` variable. At the queries and at the end, the `dist` variables are taken out of the
  distribution and reported separately.
- **Finite case splits also for `Pr`/`Ex` and loops.** Because a `dist` variable has finitely many
  values, `Pr[d == k]` and `Ex[d]` of a state-dependent `d` with finitely many values are computed
  by a case split, too; only infinitely many values are "not implemented". A loop that reads `dist`
  variables but assigns none runs once per value, with the values fixed; a loop that assigns a
  `dist` variable is "not implemented" (the last row).
- **`Pr` with comparisons.** Besides `Pr[d == k]`, `Pr[d < k]`, `<=`, `>`, `>=` (either side) are
  allowed; `k` must be a natural number, and one that depends on the state is "not implemented".
- **Numbers.** `Pr`/`Ex` are substituted as exact numbers. A comparison with an irrational value
  (e.g. e⁻¹) is decided exactly; using an irrational value as a probability or in arithmetic, and a
  value that depends on parameters, is "not implemented".
- **Z > 0 and exactness.** Z is computed exactly; Z = 0 is an `UndefinedDistributionError`, and Z
  depending on parameters is "not implemented". If the analysis of `f` is only a bound (a loop with
  a lower or upper bound), normalising it would give neither, so `infer` is "not implemented" then.
  For an argument with infinitely many values, Z ≡ 1 is proven by running `f` on the distribution
  of the arguments and checking that every argument value keeps its mass.
- **A `dist` without value.** Reading a `dist` variable before it was assigned is an
  `UndefinedDistributionError` (the semantics gives it no value).
- **Queries.** A query (`query Pr[…]`, `query Ex[…]`, `plot`) is about the program state, so a
  `dist` in it is a type error, with the hint to query a draw `y = sample(d)` instead. `Pr`/`Ex` on
  `nat` variables inside a program are a type error with the hint to wrap the code in a function
  and use `infer`.
- **Calls inside functions.** A function body sees the functions of the program, so it may call
  them and use `infer` on them (#209). Recursion (a function that calls itself, directly or
  through other functions) has a semantics, so the type checker accepts it, but the analysis ends
  with "Recursive functions are not implemented: f calls g, g calls f." (#188).
- **Not implemented: the special case Z(a) = c·rᵃ** of the sixth row. It would need a proof that Z
  has this form; it is left to the research issue.
- **Function calls.** `x = f(y)` with an argument that depends on the state ran the body on the
  marginal of the arguments and multiplied the result with the caller's distribution, so `x` came
  out independent of `y`; an `observe` in the body did not condition the program, and a call in a
  branch lost mass. Since `sample(infer(f, a))` relies on calls, calls with state-dependent
  arguments now run the body on the joint distribution, and the observations in the body
  condition the program.

#### Results

The result JSON gets a section `distributions` with the closed-form PGF of each `dist` variable,
separate from the joint generating function of the program state. The GUI shows it as a card of its
own. Implemented: one entry per variable, with one value per case if it depends on the state
(probability, `infer` text, closed form, Z, mean, coefficients; see `prodigy/analysis/result.py`);
the step trace lists the values next to each distribution.

### Queries

```
query Pr[x == 3];
query Ex[x + y];
print;
plot(x, y);
```

Queries are statements at the end of the program, introduced by keywords instead of the prefixes
`?` and `!`. No other statement may follow a query.

## Engine text

The engines (SymPy and GiNaC) read expressions of a program as strings in one format, *engine text*. It is
internal: users and language models never write it, and `str()` of an expression, instruction or program is its
`.ppy` form. Only expressions are written as engine text; instructions and programs never reach an engine as
text. There is one printer, `prodigy.language.engine_text.to_engine_text` (with `engine_text_of` for operands and
`engine_format` for templates such as `({p}) * {var} + 1 - ({p})`), and one parser,
`prodigy.distribution.engine_text.parse_engine_text`, which turns engine text (also the generating functions,
masses and coefficients an engine gives back) into SymPy.

| Construct | Engine text | `.ppy` |
|---|---|---|
| variable, parameter | its name | its name |
| natural number | `3` | `3` |
| rational literal | `1/3` as an operand in parentheses, `(1/3)` | `1/3` |
| decimal literal | `0.25` (exact: the parser reads it as `1/4` where the engine needs exact values) | `0.25` |
| power | `(x) ^ (2)` | `x ** 2` |
| `+ - * / %` | the same, compound operands in parentheses: `(x + 1) * y` | precedence rules |
| unary minus | `-x`, `-(x + 1)` | `-x` |
| comparison | `<`, `<=`, `>`, `>=`, `=` | `==` for `=` |
| `and`, `or`, `not` | `&`, `\|\|`, `not` | `and`, `or`, `not` |
| function call | `binomial(n, p)`, named arguments `f(a := 1)` | `f(a = 1)` |
| mathematical function | `exp(x)`, `log(x)`, `sqrt(x)`, `sin(x)`, `cos(x)`, `tan(x)`, `Min(x, 2)`, `Max(x, 2)` | `exp(x)`, …, `min(x, 2)`, `max(x, 2)` |
| the constant π | `acos(-1)` (a call: a name that is not called may be a variable, and GiNaC spells π `Pi`) | `pi` |
| substitution (internal) | `(e)[x/1]` | none |

Every compound operand is in parentheses, so the text does not depend on the precedence rules of the engines'
parsers; a rational or negative literal counts as compound (`x / (1/2)` is `x / (1/2)`, not `x / 1/2`). Names are read back
in one of two ways (`parse_engine_text`): either exactly the given variables and parameters are symbols and
every other name has its SymPy meaning (`E`, `pi`, `exp`), or every name that is not called is a symbol and a
called name is a function; Euler's number is written `exp(1)` for that reason. SymPy's parser evaluates Python
code, so text from users or language models is validated by the `.ppy` parser or an allowlist first and never
parsed as engine text.

## Example side by side

`.pgcl`:

```
nat n;
nat m;
nat c;
rparam p;

while (0 < n) {
    { m := m + 1 } [p] { m := m + 2 }
    c := 1 : 1/2 + 2 : 1/4 + 3 : 1/4;
    if (c = 1) { n := n - 1 } else { if (c = 2) { m := 0 } else { skip } }
}
?Pr[m = 5]
```

`.ppy`:

```
n, m: nat;
param p: real;

while (n > 0) {
    {m = m + 1;} [p] {m = m + 2;}
    c: nat = categorical({1: 1/2, 2: 1/4, 3: 1/4});
    switch (c) {
        case 1: { n = n - 1; }
        case 2: { m = 0; }
    }
}
query Pr[m == 5];
```

In the `.ppy` version, `c` is declared inside the loop body, so it is marginalised out at the end of
every iteration and does not appear in the loop invariant. In the `.pgcl` version it is a variable
of the whole program.

## Still open

- The exact form of `plot` and `optimize`.

