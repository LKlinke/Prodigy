(ppy_reference)=
# Language reference (`.ppy`)

`.ppy` is Prodigy's program syntax: curly-brace blocks and semicolons, with Python's operators
and declarations. Files with the extension `.ppy` are read in it; the examples in `pgfexamples/`
are written in it. The original pGCL syntax (`.pgcl`) **was removed in v0.6.0**, together with
`prodigy convert`: convert old programs with Prodigy v0.5.x. The reasons for the design are in
{doc}`language-design`.

```text
# geometric distribution: count the tails before the first head
c: nat;
x: nat = 1;
while (x == 1) {
    {x = 0;} [1/2] {c = c + 1;}
}
query Pr[c == 2];
query Ex[c];
```

## Programs

A program is a sequence of declarations and statements, followed by its queries. Declarations
of constants, parameters and functions (`const`, `param`, `def`) may stand anywhere at the top
level; variables may be declared anywhere (see [Declarations and scope](#declarations-and-scope)).
No statement may follow a query.

Every statement ends with `;`; statements with a block (`if`, `while`, `loop`, `switch`, choice)
end with their closing brace. Indentation and line breaks carry no meaning.

### Comments

`#` starts a comment that runs to the end of the line. `/* … */` encloses a comment that may span
lines and stand inside an expression; it does not nest. `//` is floor division, not a comment.

### Names and keywords

Names consist of letters, digits and `_` and do not start with a digit. These words are reserved
and cannot be used as names:

`abort`, `and`, `bool`, `case`, `categorical`, `const`, `def`, `default`, `dist`, `else`,
`false`, `if`, `infer`, `loop`, `nat`, `not`, `observe`, `optimize`, `or`, `param`, `plot`,
`print`, `query`, `real`, `return`, `sample`, `skip`, `switch`, `true`, `while`.

The names of the built-in distributions (`unif`, `geometric`, …) cannot be used for functions.

### Literals

- natural numbers: `0`, `42`;
- decimals: `0.5`, `1e-3`; they are exact (`0.1` is 1/10, not a binary float);
- fractions are written as divisions of literals: `1/3`;
- `true`, `false`;
- infinity: `∞` or `\infty`.

## Types

| Type | Values |
|---|---|
| `nat` | natural numbers 0, 1, 2, … |
| `nat[a, b]` | natural numbers from `a` to `b` (bounds are expressions over literals and constants) |
| `bool` | `true`, `false`; counted as 1 and 0 in the generating function |
| `real` | rational numbers; for parameters |
| `dist` | a distribution, the value of `infer(…)` (see [Nested inference](#nested-inference)) |

A value assigned to a `nat` variable must be a natural number in every state; Prodigy never
rounds (`x = x / 2` is only accepted where `x` is even). A `bool` variable accepts boolean
expressions and expressions that are provably 0 or 1 (e.g. `bernoulli(p)`). A comparison or
boolean operation on the right-hand side, e.g. `b = x < 2` or `b = not c`, is the case split
`if (x < 2) { b = true } else { b = false }`.

The other direction is allowed but warned about: assigning a `bool` to a `nat` variable (`x = x < 2`,
`x = true`, `x = b` with `b: bool`) is an implicit cast, `true` becomes 1 and `false` becomes 0. The
warning ("implicit cast from bool to nat (true → 1, false → 0)") shows at the right-hand side
in the GUI and on stderr of the command line; the result does not change.

## Declarations and scope

```text
x, y: nat;                  # several variables of one type
z: nat[0, 10] = 3;          # bounds and an initial value
const N: nat = 10;          # a constant; the type may be left out: const N = 10;
param p: real;              # a parameter (real or nat)
```

**Variables.** `names: type;` or `name: type = e;` declares variables. An initial value needs a
single variable (`x, y: nat = 0;` is an error).

- *At the top level, before the first statement,* declarations declare the program's inputs.
  Without a value, they start at 0 unless an input distribution is given (`prodigy main FILE
  INPUT`, the GUI's *Input*). With a value, the value is assigned at that place.
  An input distribution is a generating function in the program variables, e.g. `1/(2 - x)` or
  `exp(3*(x - 1))`. It is accepted only when Prodigy proves that it is a power series at 0 with
  non-negative coefficients and finite mass; otherwise the analysis refuses it with a message
  that names the input and the reason (a negative coefficient, infinite mass, a pole at 0, or
  that the property could not be proven). Polynomials and rational functions are checked
  exactly, as far as their denominators allow (products of `c - R` with constants `c > 0` and
  `R` with non-negative coefficients; in one variable with rational coefficients, also any
  denominator with a unique dominant simple pole, e.g. `(3*x^3 - 16*x)/(x^2 + 8*x - 16)`),
  `exp(G)` when `G` minus its constant term is such a series, `A - B*(1 - r*x)^a` with
  `0 < a < 1`, and sums and products of these. A form `G(x^m)` (e.g. `1 - sqrt(1 - x^2)`) is
  checked as `G(x)`, and `G / x^k` as `G` when the coefficients of `G` below `x^k` vanish (e.g.
  `(1 - sqrt(1 - x^2))/x`). A `real` parameter has no known sign, so an input like
  `p*x + 1 - p` is refused; a `nat` parameter is non-negative.
- *At the top level, after the first statement,* a declaration starts at its value, or at 0
  (`false`).
- *Inside a block* (a loop body, a branch, a `case`, a choice), a declaration is **block-scoped**:
  the variable exists from its declaration to the end of the block. It starts at its value or 0 in
  every execution of the block, and at the end of the block it is marginalised out of the
  distribution, so it neither appears in the output nor in a loop's invariant. Only `nat` and
  `bool` variables can be declared in a block. A block variable may not hide another name (a
  variable of the program or function, a constant, a parameter, or a variable of an enclosing
  block); the same name may be declared in blocks that do not contain each other, with the same
  type.

Every variable must be declared before it is used.

**Constants.** `const N: nat = e;` (or `const N = e;`) gives a name to a value. The value is
substituted everywhere before the analysis: in probabilities, assignments, guards, observations,
queries, function bodies, the input distribution, `loop(N)`, bounds `nat[0, N]` and arguments
such as `unif(1, N)`. Results show the value, never the name. `e` may use the constants declared
before and parameters; a constant that uses a parameter is a symbolic expression
(`param p: real; const q = 1 - p;`).

**Parameters.** `param p: real;` or `param n: nat;` declares an unknown symbol. Prodigy computes
with it symbolically (e.g. a choice `[p]` or `geometric(p)`), and parameter synthesis searches for
values of it. Parameters have no bounds.

`const`, `param` and `def` are allowed at the top level only.

## Statements

| Statement | Meaning |
|---|---|
| `x = e;` | assignment |
| `x = D;` | sampling from a built-in distribution `D`, e.g. `x = unif(1, 6);` (see [Distributions](#built-in-distributions)) |
| `skip;` | does nothing |
| `abort;` | ends the run without a result; its mass is lost (it does not count as a violated observation) |
| `observe(g);` | conditioning: keeps the runs in which `g` holds; the others count as violated observations and the rest is renormalised |
| `if (g) { … }` | `else { … }` and `else if (g) { … }` are optional; a missing `else` does nothing |
| `{ … } [p] { … }` | probabilistic choice: the first block with probability `p`, the second with `1 − p`; `p` may depend on program variables (see below) |
| `switch (x) { case 1: { … } case 2, 3: { … } default: { … } }` | runs the block of the first `case` whose value equals `x`; `default` (optional) otherwise. No fall-through. `switch` takes a variable, not an expression |
| `while (g) { … }` | loop; how it is analysed is chosen per loop (loop strategies, see {doc}`gui` and {doc}`cli`) |
| `loop(n) { … }` | runs the block `n` times; `n` is a natural literal or a constant |
| `query { x = e; observe(g); }` | kept from `.pgcl`: a block of exactly one assignment and one observation, analysed on a finite distribution. It draws `x` again until `g` holds; `e` must not read `x` (not implemented): copy `x` into another variable before the block |
| `;` | an empty statement |

Probabilities `p` are expressions over literals and parameters. A choice with more than two
branches is a `switch` on a variable drawn from `categorical` (see below), or a nested choice.

## Expressions

### Operators

From the weakest to the strongest binding:

| Operators | Meaning |
|---|---|
| `or`, `\|\|` | disjunction |
| `and`, `&&` | conjunction |
| `not`, `!` | negation |
| `<`, `<=`, `>`, `>=`, `==` | comparison (does not chain: `a < b < c` is an error) |
| `+`, `-` | addition, subtraction (left-associative); on `nat`, `-` is truncated at 0 (see below) |
| `*`, `/`, `//`, `%` | multiplication, rational division, floor division, modulo (left-associative) |
| `-` (unary) | negation |
| `**` | power (right-associative; `-x ** 2` is `-(x ** 2)`) |

The canonical spelling is `and`/`or`/`not`; the pretty printer and all messages write it.
As in Python, `not` (and `!`) binds weaker than the comparisons: `not x == 1` is `not (x == 1)`.
Parentheses group as usual. Square brackets are not an expression: there are no Iverson brackets
`[g]` (a condition as the number 0 or 1); a program that uses them, or the former `tick(e)`
statement, is rejected with a syntax error at its position.

**Subtraction.** On natural numbers, `a - b` is `max(a - b, 0)` (monus): `3 - 5` is `0`, and
`(n - 7) + 7` is `7` for `n = 5`, in assignments, guards and queries alike. This follows from the
semantics of pGCL, which defines only the decrement `x--` (with `0-- = 0`): `a - b` decrements `a`
`b` times, with `b` evaluated first. So `a - (b + c) = (a - b) - c`, but `a - b + b = a` only if
`a ≥ b`. A subtraction of two variables that both take infinitely many values is exact if they
are independent, and otherwise for many rational generating functions (the result can contain a
square root); in the remaining cases it ends with "not implemented". Details:
{doc}`language-design`.

Because `+` and `-` bind equally and associate to the left, `x - y + z` is `(x - y) + z`, and
the truncation happens before the `+`: for `x = 1, y = 2, z = 3` it is `3`, not `x + z - y = 2`.
The GUI and the command line warn about it, with the position of the expression: "`x - y + z`:
`-` is truncated at 0 before `+` is applied; write `(x - y) + z` to keep it, or `(x + z) - y` for
integer arithmetic." Explicit parentheses state that the grouping is intended and silence the
warning. Chains `a - b - c`, products `(a - b) * c` and subtractions of constants are not
reported either, and `a - (b - c)` needs its parentheses, so it is never reported. In the GUI the
warning is an editor hint at the expression; on the command line it is printed on stderr, so
`--json` stays clean, and the result lists it in `warnings` as "line L, column C: …". It applies
to queries as well as to instructions.

```text
x = x - y + z;        # warning: (x - y) + z
x = (x - y) + z;      # no warning: the grouping is stated
x = (x + z) - y;      # integer arithmetic: no truncation before the +
x = x - y - z;        # no warning
```

**Division.** `/` is rational division and never rounds: in a guard, `x / 2 <= 1` means
`x <= 2`; assigned to a `nat` variable, the result must be a natural number. `e // q` rounds down
as in Python (`7 // 2 == 3`), in guards and assignments alike; `q` must be a positive natural
literal or constant. `e % q` is the remainder. How these are computed on infinite distributions,
and when they are exact, is described in {ref}`semantics_notes` (sections "Division", "Modulo" and
"Floor division").

**Guards.** Conditions of `if`, `while`, `observe` and `query Pr[…]` are boolean expressions;
comparisons are evaluated over the rationals (see "Guards" in {ref}`semantics_notes` for what can
be filtered on infinite distributions). A guard of `if` or `while` and the condition of `observe`
must be of type `bool`: a `bool` variable (`if (b)`), a comparison or a combination with `!`, `&&`
and `||`. A number such as `if (x)` with `x: nat` or `if (bernoulli(1/2))` is a type error,
reported with its line when the program is read; write a comparison (`if (x > 0)`). A draw inside
a guard, an observation or a query (`if (geometric(1/2) > 2)`) is not implemented; draw the value
into a variable first.

### Mathematical functions and `pi`

| Expression | Meaning | Type |
|---|---|---|
| `exp(e)`, `log(e)` | exponential, natural logarithm | `real` |
| `sqrt(e)` | square root | `real` |
| `sin(e)`, `cos(e)`, `tan(e)` | trigonometric functions (radians) | `real` |
| `min(a, b, …)`, `max(a, b, …)` | minimum and maximum of two or more numbers | the wider argument type, at least `nat` |
| `pi` | the constant π | `real` |

The arguments are numbers (a `bool` counts as 0 or 1, as in `true + true`). They are words of the
expression language, not reserved: a program may still declare a variable, parameter or constant
`pi`, or a function `exp`, and then the declared name is meant wherever it is visible (in a block
from its declaration on, in a function its own variables and the program's constants and
parameters), so no program changes its meaning. A `real` value cannot be assigned to a `nat`
variable (`x = exp(1);` is a type error); `min` and `max` of natural numbers are natural.

The analysis does not compute with them yet: a program that uses one is accepted, and its
analysis ends with "The function exp (…) is not implemented in the analysis yet" (or "The constant
pi …"), naming the construct. Analysis results may contain them (e.g. `exp(-2)` for a Poisson
distribution).

### Built-in distributions

A built-in distribution is sampled by assigning it to a variable, `x = unif(1, 6);`, or inside
the right-hand side of an assignment, `x = geometric(1/2) + 1;`. Every occurrence is a draw of its
own, so `x = geometric(1/2) + geometric(1/2);` is the sum of two independent draws. A draw may
also be the argument of a distribution (`binomial(unif(1, 3), 1/2)`) or of a function, and the
count of `iid`. Prodigy draws each of them into a helper variable first, in the state before the
assignment, assigns the expression and removes the helpers again. All arguments are positional
and required.

| Distribution | Values |
|---|---|
| `bernoulli(p)` | 1 with probability `p`, else 0 |
| `geometric(p)` | `k` with probability `(1 − p)^k p`, `k ≥ 0` |
| `poisson(l)` | Poisson with mean `l` |
| `logdist(p)` | logarithmic distribution |
| `binomial(n, p)` | binomial with `n` trials |
| `negative_binomial(r, p)` | the number of failures before the `r`-th success: `k` with probability `C(k + r − 1, k) (1 − p)^k p^r`, `k ≥ 0`; the same as `iid(geometric(p), r)`. `r` is a natural number, `p` lies in `(0, 1]` |
| `unif(a, b)` | uniform on `a, …, b` (also `unif_d`) |
| `iid(D, n)` | the sum of `n` independent samples of `D` (a distribution or a probability generating function); `n` is a variable, a natural number or a draw such as `geometric(1/2)` |
| `sample_pgf(G, x)` | `x` drawn from the probability generating function `G` in `x` (the second argument is the assigned variable) |
| `categorical({v1: p1, v2: p2, …})` | `v1` with probability `p1`, …; the values may be expressions over the variables; `categorical(p0, p1, …, pn)` for the values `0, …, n` |

The arguments may depend on program variables, e.g. `x = bernoulli(1/k);`, and so may the
probability of a choice. Prodigy computes this exactly by a case split over the values of the
variables if they take finitely many values (for example in every iteration of an unrolled loop);
for infinitely many it answers "not implemented", except for choice probabilities rational in one
variable such as `1/(k + 1)`, the ratio `x/n` of two variables, and `x = unif(0, n)`, which act as
operators on the generating function. A value that is not admissible (a probability
outside of `[0, 1]`, `geometric(p)` with `p = 0`, `unif(a, b)` with `a > b`, a division by zero) in a
reachable state is an error. Details: {doc}`language-design`.

The generating function `G` of `sample_pgf(G, x)` and `iid(G, n)` must be a *probability*
generating function: a power series at 0 with non-negative coefficients and mass `G(1) = 1`.
Sub-distributions (mass below 1) are not allowed; a program that may lose mass says so with a loop
or an `observe`. Prodigy checks `G` with the rules of input distributions (see above) and the
value at 1. If it is refuted (`sample_pgf(2*x, x)` has mass 2, `sample_pgf(1 - x + x^2, x)` a
negative coefficient), the program is rejected: by the type checker when it can tell, otherwise
by the analysis when it reaches the sampling. If it cannot be proven, the analysis goes on with a
warning; without parameters, the result then has no guarantee (`unknown`). With parameters, the
result holds for the parameter values for which `G` is a probability generating function, as for
`geometric(p)` and the other distributions with parametric arguments (parameters have no declared
range yet, so a `real` parameter's sign is unknown).

`iid(G, n)` and `sample_pgf(G, x)` read `G` as a generating function in the *assigned* variable
`x := iid(G, n)`. If `G` mentions another program variable `y` (e.g. `x = iid(1/2 + y/2, n)`), `y` is
not a value that is drawn: the analysis substitutes `G^n` for `x` in the generating function of the
current distribution as it stands (a *raw substitution*), so `y` stays a formal variable of that
generating function and is not sampled independently of the other variables. Loop invariants use this
(`y` marks the values of `y` that the invariant counts), but for a program that means "`n`
independent samples", draw the values into a variable first. The substitution is not checked against
this reading: Prodigy does not reject such a `G` (the type checker only requires a program variable or
a natural number as `n`, and the assigned variable as the second argument of `sample_pgf`).

The probabilities of `categorical` are literals and must sum to 1; this is checked when the
program is read. `categorical`, `infer` and `sample` stand only as a whole right-hand side (of an
assignment, an initial value, a `return` or an argument).

## Functions

```text
def f(a: nat, b: nat) -> nat {
    s: nat = a + b;
    return s;
}

x = f(2, 3);
y = f(2, b = 3);
```

- A function takes parameters with types and returns a natural number (`-> nat` may be left out;
  other return types are not implemented yet). Its body ends with `return e;`.
- Variables declared in the body are local to the function and start at their value or 0.
- Arguments are passed by position, optionally by name (`b = 3`); named arguments come after the
  positional ones. Calls are checked against the number and the names of the parameters.
- A call `x = f(…);` runs the body on the distribution of the arguments and assigns the
  distribution of the returned value to `x`.
- A function may be declared after the code that calls it.
- A function may call other functions (also with `infer`). Recursion, a function that calls itself
  directly or through other functions, is accepted by the type checker, but its analysis is not
  implemented yet: it ends with "Recursive functions are not implemented: f calls f."

## Nested inference

```text
def claims(risk: nat) -> nat {
    c: nat = binomial(3, 1/4);
    observe(c >= risk);
    return c;
}
d: dist = infer(claims, 1);   # the distribution of c, given c >= 1
x: nat = sample(d);           # an independent draw from d
y: nat = sample(d);           # another one, independent of x
if (Ex[d] > 1 and Pr[d == 1] < 3/4) { … }
```

- `infer(f, args…)` is the distribution of the value that `f(args…)` returns, **given** that the
  call terminates and passes every `observe` in `f`: the sub-distribution of the results divided by
  its mass Z. A value of type `dist` holds such a distribution. If Z = 0 (no run terminates and
  passes the observations), the value is undefined and the analysis ends with an error
  (`UndefinedDistributionError`); this is not a violated observation of the program. The
  observations inside `f` do not condition the program that calls `infer`.
- `sample(d)` draws a value from `d`, independently of every other draw: two `sample(d)` give two
  independent values. `e = d` copies the distribution; assigning `d` later does not change `e`.
- `Pr[d == k]` (also `<`, `<=`, `>`, `>=`) and `Ex[d]` are `real` numbers, for a `dist` variable
  `d` and a natural number `k`. They may stand wherever a `real` expression may, e.g. in guards and
  as probabilities: `{ … } [Pr[d == 0]] { … }`, `bernoulli(Ex[d] / 10)`. `Ex[d]` may be `∞`.
- A `dist` may be passed to a function: `def g(e: dist) -> nat { a: nat = sample(e); return a; }`.
- `infer` and `sample` are the whole right-hand side of an assignment or a declaration
  (`return sample(e);` works, too). `infer` is available inside functions, too.
- `Pr[…]` and `Ex[…]` inside a program are only about `dist` values. For the probability of an
  event of the program state, wrap the code in a function and use `infer`. Queries are about the
  program state, so a `dist` cannot appear in a query; query a draw instead
  (`y = sample(d); query Ex[y];`, which by the law of total expectation is the mean of `Ex[d]`).

### What the analysis computes

Every program above has a well-defined semantics (see {doc}`language-design`). The analysis
computes these cases exactly, on all engines:

| Case | How |
|---|---|
| the arguments of `infer` do not depend on the program state | the closed-form generating function G of the normalised distribution; `x = sample(d)` multiplies by G(x) |
| copies, several draws, a `dist` as function argument | one factor G per draw |
| `Pr[d == k]`, `Ex[d]` | a coefficient or the derivative at 1 of G, substituted as a number |
| arguments that depend on the state with finitely many values | a case split over the values |
| arguments with infinitely many values, `f` without `observe` and terminating almost surely | `sample(d)` is the call `f(a)` (Z = 1 is proven when `infer` runs) |
| a loop that reads `dist` variables but assigns none | the `dist` values are fixed while the loop runs, so the loop strategies do not see them |

Z > 0 is proven, and the normalisation is exact: if the analysis of `f` gives only a bound (a
loop in `f` with a lower or upper bound), `infer` is not computed. These cases end with a "not
implemented" error that names the construct:

- arguments with infinitely many values when `f` has `observe` (Z may depend on them);
- `Pr`/`Ex` of a `dist` that depends on the state with infinitely many values;
- assigning a `dist` inside a loop (a `dist` value in the state of a loop);
- `Pr[d == k]` with a `k` that depends on the state, and `Pr`/`Ex` that depend on parameters;
- an irrational `Pr`/`Ex` (e.g. Pr[d == 0] = e⁻¹ for `poisson(1)`) used as a probability or in
  arithmetic; comparisons with it are decided exactly.

At the end, and at the queries, the `dist` variables are not part of the program's distribution;
their values are reported separately (the section `distributions` of the result JSON, a card in
the GUI). Examples: the GUI category *Inference · nested* (`pgfexamples/dice/random_threshold_die.ppy`,
`coins/fair_coin_from_biased.ppy`, `bayes/posterior_predictive_claims.ppy`).

## Queries

Queries come after all statements and are answered on the output distribution, in this order:

| Query | Answer |
|---|---|
| `query Pr[g];` | the probability of the condition `g` |
| `query Pr[x];` | the marginal distribution of the variable `x` |
| `query Ex[e];` | the expected value of `e` (a variable, a literal, or `+`, `-`, `*`, `//`, `**` of them) |
| `query Var[e];` | the variance of `e`, `Ex[e * e] − Ex[e]²` |
| `query Cov[e, f];` | the covariance of `e` and `f`, `Ex[e * f] − Ex[e] · Ex[f]` |
| `print;` | the whole distribution |
| `plot(x);`, `plot(x, y);` | a bar chart of the marginal of `x` or the joint distribution of `x` and `y`; an optional third argument limits it: a natural number of terms, a probability threshold, or `∞` |
| `optimize(e, p, MAX);` | the value of the parameter `p` that maximises (`MIN`: minimises) `e` on the output distribution |

**Variance, covariance and higher moments.** `Var` and `Cov` are exact: each expected value is a
derivative of the generating function at 1, so they work on all engines and with parameters
(`geometric(p)` gives `Var[x] = (1 − p)/p²`). Higher moments are expectations of powers:
`query Ex[x ** 3];` is the third raw moment, and `Ex[x * (x - 1)]` the second factorial moment.
Their guarantees are stricter than the one of `Ex`:

- A variance or covariance is not monotone in the distribution, so a lower or upper bound of the
  distribution gives no bound of it: for an approximate loop result (bound `lower` or `upper`)
  the query is reported as not computed, with that reason. Use a strategy with an exact result.
- They need a distribution of mass 1. If an `abort`, an error or a non-terminating loop removed
  mass, the query is not computed (`Ex[…]` still gives the unnormalised moment).
- `Var[e] = ∞` if `Ex[e]` is finite but `Ex[e * e]` is infinite. If `Ex[e]` is infinite, the
  variance is undefined, and so is a covariance with an infinite moment: the query is not computed,
  with a message naming the moment. A value is never `nan`.

Results and messages name queries, loop guards and instructions in `.ppy`: `x == 1 and y < 3`
(the result JSON keeps the key `syntax`, always `ppy`, see {doc}`gui`).

## Differences from the removed `.pgcl` syntax

For reading programs written for Prodigy v0.5 and older (the syntax was removed in v0.6.0):

| `.pgcl` | `.ppy` |
|---|---|
| `x := e` | `x = e` |
| `x = e` (comparison) | `x == e` |
| `&`, `\|\|`, `not` | `and`, `or`, `not` (also `&&`, `\|\|`, `!`) |
| `x^2` | `x ** 2` |
| `//` comment | `#` comment, `/* … */`; `//` is floor division |
| `nat x;` at the start | `x: nat;` anywhere, block-scoped in blocks |
| `nat x [0, 10];` | `x: nat[0, 10];` |
| `rparam p; nparam n;` | `param p: real; param n: nat;` |
| `const N := 10;` | `const N: nat = 10;` |
| `else { skip }` required | `else` optional, `else if` |
| `x := 1 : 1/6 + 2 : 5/6` | `x = categorical({1: 1/6, 2: 5/6});` |
| `fun f := { nat a; … return e; }` | `def f(a: nat) -> nat { … return e; }` |
| `f(a := 2)` | `f(a = 2)` |
| `d := infer { f(2) }`, `x := sample { d }` | `d = infer(f, 2)`, `x = sample(d)` |
| `?Pr[g]`, `?Ex[e]`, `?Var[e]`, `?Cov[e, f]`, `!Print`, `!Plot[x, y, 10]`, `?Opt[e, p, MAX]` | `query Pr[g];`, `query Ex[e];`, `query Var[e];`, `query Cov[e, f];`, `print;`, `plot(x, y, 10);`, `optimize(e, p, MAX);` |

## Grammar

The [Lark](https://lark-parser.readthedocs.io/) grammar ({mod}`prodigy.language.ppy_grammar`) that
{mod}`prodigy.language.ppy_parser` is built from. The parser turns sugar (`else if`, `switch`, `categorical`, declarations with values)
into the program representation (the AST), and reports errors with line and column.

```{literalinclude} _generated/ppy.lark
:language: text
```
