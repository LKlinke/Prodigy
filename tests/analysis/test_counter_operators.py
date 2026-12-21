"""
Probabilities rational in a counter, applied as operators on the generating function, and occupation invariants that
are exponential polynomials (#323); see :mod:`prodigy.distribution.gf.weighting`. The rules for
exponential and logarithmic polynomials themselves are tested in ``tests/distribution/test_exp_log_polynomial.py``.
"""
from fractions import Fraction

import pytest
import sympy

from prodigy.analysis.config import ForwardAnalysisConfig
from prodigy.language.expression_forms import SimpleFractions, is_probability_on_naturals, simple_fractions
from prodigy.analysis.loop_strategies import Bound
from prodigy.analysis.values import sym
from prodigy.analysis.session import AnalysisSession
from prodigy.distribution.gf.rules.equality import decide_equal
from prodigy.language import parse_program
from prodigy.language.ppy_parser import parse_ppy_expr
from tests.distribution.engines import ENGINES, ENGINES_THAT_INTEGRATE, skip_unless_installed
from tests.examples.catalog import example

EXAMPLE = example("poisson_from_coins_choice")
INVARIANT = "ok*exp(k/2)*(1 + stop/2) + (k/2 - 1)*exp(k/2) + 1"

k, x, ok, stop = sympy.symbols("k x ok stop")


def _run(source, engine, decisions=None):
    skip_unless_installed(engine)
    config = ForwardAnalysisConfig(engine=engine)
    session = AnalysisSession(parse_program(source, "ppy"), source=source, config=config,
                              decisions=decisions or {}, capture_output=True)
    return session.run().to_json()


def _occupation_invariant(invariant):
    return {"0": {"strategy": "check-occupation-invariant", "params": {"invariant": invariant}}}


def _equal(value, expected) -> bool:
    # read back as Prodigy reads results: Euler's number must be written exp(1), not E (a symbol for sym)
    parsed = sym(value)
    parsed = parsed.xreplace({s: sympy.Symbol(s.name) for s in parsed.free_symbols})  # without assumptions
    return decide_equal(parsed, sympy.S(expected)) is True


# --- the Poisson example --------------------------------------------------------------------------------------

@pytest.mark.parametrize("engine", ENGINES_THAT_INTEGRATE)
def test_poisson_from_coins_choice_is_exact(engine):
    result = _run(EXAMPLE.read_text(), engine, _occupation_invariant(INVARIANT))
    assert result["status"] == "ok", result.get("error")
    loop = result["loops"][0]
    assert loop["kind"] == Bound.EXACT
    certificate = loop["certificates"][0]
    assert certificate["nonnegative"] is True
    assert certificate["finite_mass"] is True
    assert _equal(certificate["mass"], 1 + sympy.exp(sympy.Rational(1, 2)))
    half = sympy.Rational(1, 2)
    # the output distribution, computed from the invariant: Poisson(1/2) in k after conditioning on ok = 1
    assert _equal(result["distribution"]["closed_form"], ok * stop * sympy.exp((k - 1) / 2))
    expected = [sympy.exp(-half), sympy.exp(-half) / 2, sympy.exp(-half) / 8, half]  # Poisson(1/2)
    for query, value in zip(result["queries"], expected):
        assert query["bound"] == Bound.EXACT
        assert _equal(query["value"], value), (query["value"], value)


@pytest.mark.parametrize("engine", ENGINES_THAT_INTEGRATE)
@pytest.mark.parametrize("invariant, verdicts", [
    pytest.param(INVARIANT + " + 1", ("refuted",), id="off-by-a-constant"),
    pytest.param("ok*exp(k/3)*(1 + stop/2) + (k/2 - 1)*exp(k/2) + 1", ("refuted", "unknown"),
                 id="wrong-derivative"),
    # the guard part does not vanish at k = 0 by the right amount: the integral gets a wrong constant
    pytest.param("ok*(exp(k/2) + 1)*(1 + stop/2) + (k/2 - 1)*exp(k/2) + 1", ("refuted",), id="wrong-value-at-0"),
    pytest.param("ok*exp(k/2)*(1 + stop/2) + (k/2 - 1)*exp(k/2)", ("refuted",), id="integral-not-0-at-0"),
])
def test_wrong_candidates_are_rejected(engine, invariant, verdicts):
    result = _run(EXAMPLE.read_text(), engine, _occupation_invariant(invariant))
    loop = result["loops"][0]
    assert loop["kind"] == Bound.UNKNOWN
    assert loop["certificates"][0]["verdict"] in verdicts
    assert all(query["bound"] == Bound.UNKNOWN for query in result["queries"])


@pytest.mark.parametrize("engine", ENGINES_THAT_INTEGRATE)
def test_independent_factor_keeps_the_result_exact(engine):
    # an independent geometric factor 1/(2 - j): a product over disjoint variables, decided factor by factor
    source = EXAMPLE.read_text().replace("stop: nat = 0;", "stop: nat = 0;\nj: nat = geometric(1/2);")
    result = _run(source, engine, _occupation_invariant(f"({INVARIANT})/(2 - j)"))
    assert result["status"] == "ok", result.get("error")
    loop = result["loops"][0]
    assert loop["kind"] == Bound.EXACT
    assert loop["certificates"][0]["nonnegative"] is True


@pytest.mark.parametrize("engine", ENGINES_THAT_INTEGRATE)
def test_unproven_non_negativity_gives_unknown(engine):
    # the factor 1 - p + p*j has non-negative coefficients only for p in [0, 1]; parameters have no known sign
    source = EXAMPLE.read_text().replace("stop: nat = 0;", "stop: nat = 0;\nparam p: real;\nj: nat = bernoulli(p);")
    result = _run(source, engine, _occupation_invariant(f"({INVARIANT})*(1 - p + p*j)"))
    assert result["status"] == "ok", result.get("error")
    loop = result["loops"][0]
    assert loop["kind"] == Bound.UNKNOWN
    assert loop["certificates"][0]["nonnegative"] is None
    assert all(query["bound"] == Bound.UNKNOWN for query in result["queries"])


# --- loop-free programs ---------------------------------------------------------------------------------------

LOOP_FREE = """k: nat = poisson(1);
x: nat = 0;
{x = 1;} [1/(k + 1)] {x = 2;}
if (k == 0) {x = x + 5;}
query Pr[x == 6];
query Pr[x == 1];
query Pr[x == 2];
"""

LOOP_FREE_SHIFT = """k: nat = poisson(1);
x: nat = 0;
{x = 1;} [1/(k + 2)] {x = 2;}
query Pr[k == 0 and x == 1];
query Pr[k == 1 and x == 1];
query Pr[k == 1];
query Ex[k * x];
"""


LOOP_FREE_TWO_POLES = """k: nat = poisson(1);
x: nat = 0;
{x = 1;} [2/((k + 1)*(k + 2))] {x = 2;}
query Pr[x == 1];
query Pr[k == 0 and x == 1];
"""


@pytest.mark.parametrize("engine", ENGINES_THAT_INTEGRATE)
@pytest.mark.parametrize("source, expected", [
    # Pr[x = 1] = Σ_n e^(-1)/n! · 2/((n + 1)(n + 2)) = 2/e · Σ_n 1/(n + 2)! = 2 - 4/e
    pytest.param(LOOP_FREE_TWO_POLES, [2 - 4 * sympy.exp(-1), sympy.exp(-1)], id="two-poles"),
    # x = bernoulli(p) is {x = 1} [p] {x = 0}; Σ_n e^(-1)/n! · 1/(n + 1) = 1 - 1/e, Σ_n e^(-1)/n! · 1/(n + 2) = 1/e
    pytest.param("k: nat = poisson(1);\nx: nat = bernoulli(1/(k + 1));\nk = bernoulli(1/(k + 2));\n"
                 "query Pr[x == 1];\nquery Pr[k == 1];\n", [1 - sympy.exp(-1), sympy.exp(-1)], id="bernoulli"),
    # Pr[x = 1] = Σ_(n≥1) e^(-1)/n! · 1/(n + 1) = 1 - 2/e
    pytest.param(LOOP_FREE, [sympy.exp(-1), 1 - 2 * sympy.exp(-1), sympy.exp(-1)], id="1/(k+1)"),
    # Ex[k·x] = Σ_n e^(-1)/n! · n · (2 - 1/(n + 2)) = 1 + 2/e
    pytest.param(LOOP_FREE_SHIFT, [sympy.exp(-1) / 2, sympy.exp(-1) / 3, sympy.exp(-1), 1 + 2 * sympy.exp(-1)],
                 id="1/(k+2)"),
])
def test_loop_free_choices_are_exact(engine, source, expected):
    result = _run(source, engine)
    assert result["status"] == "ok", result.get("error")
    for query, value in zip(result["queries"], expected):
        assert query["bound"] == Bound.EXACT
        assert _equal(query["value"], value), (query["value"], value)


@pytest.mark.parametrize("engine", ENGINES_THAT_INTEGRATE)
def test_rational_integrand_is_integrated_by_sympy(engine):
    # a geometric k: ∫_0^k 1/(2 - t) dt = log(2) - log(2 - k), proposed by SymPy and certified by its derivative
    result = _run("k: nat = geometric(1/2);\nx: nat = 0;\n{x = 1;} [1/(k + 1)] {x = 2;}\n"
                  "query Pr[x == 1];\nquery Pr[k == 2 and x == 1];", engine)
    assert result["status"] == "ok", result.get("error")
    for query, value in zip(result["queries"], [sympy.log(2), sympy.Rational(1, 24)]):
        assert query["bound"] == Bound.EXACT
        assert _equal(query["value"], value), (query["value"], value)


@pytest.mark.parametrize("engine", ENGINES)
def test_integrand_without_certified_antiderivative_is_not_implemented(engine):
    # exp(k - 1)/(2 - k) (Poisson plus geometric): SymPy's antiderivative is the exponential integral Ei, which
    # is not certified as analytic at 0
    result = _run("k: nat = poisson(1);\nj: nat = geometric(1/2);\nk = k + j;\nx: nat = 0;\n"
                  "{x = 1;} [1/(k + 1)] {x = 2;}\nquery Pr[x == 1];", engine)
    assert result["status"] == "error"
    message = result["error"]["message"]
    assert "1 / (k + 1)" in message and "not implemented" in message


# --- units ----------------------------------------------------------------------------------------------------

def _pr(alpha, *poles):
    return SimpleFractions(Fraction(alpha), tuple((Fraction(beta), shift) for beta, shift in poles))


def _counter_probability(probability):
    """The probability in k as simple fractions, if it is a probability for every natural k (an operator form)."""
    fractions = simple_fractions(parse_ppy_expr(probability), "k")
    return fractions if fractions is not None and fractions.terms and is_probability_on_naturals(fractions) else None


@pytest.mark.parametrize("probability, expected", [
    ("1/(k + 1)", _pr(0, (1, 1))),
    ("k/(k + 1)", _pr(1, (-1, 1))),
    ("1 - 1/(k + 1)", _pr(1, (-1, 1))),
    ("1/(2*k + 2) + 1/2", _pr("1/2", ("1/2", 1))),
    ("1/(k + 3)", _pr(0, (1, 3))),
    ("2/((k + 1)*(k + 2))", _pr(0, (2, 1), (-2, 2))),  # two poles
    ("2/(k + 1)", None),  # 2 at k = 0
    ("3/((k + 1)*(k + 2))", None),  # 3/2 at k = 0
    ("(k + 3)/((k + 1)*(k + 2))", None),  # 3/2 at k = 0
    ("1/k", None),  # undefined at k = 0
    ("1/(k - 1 + 2)", None),  # k - 1 is a monus for k = 0
    ("1/(k*k + 1)", None),  # complex poles
    ("1/((k + 1)*(k + 1))", None),  # a double pole
    ("1/(k + 1/2)", None),
])
def test_simple_fractions_shapes(probability, expected):
    assert _counter_probability(probability) == expected


def test_simple_fractions_need_one_variable():
    assert simple_fractions(parse_ppy_expr("k / (k + j + 1)"), "k") is None


@pytest.mark.parametrize("engine", ENGINES_THAT_INTEGRATE)
def test_values_with_eulers_number_keep_their_float(engine):
    # Pr[x = 1] = (e - 2)/e: SymPy prints e as E, which Prodigy would read back as a symbol
    result = _run(LOOP_FREE, engine)
    query = result["queries"][1]
    assert "E" not in query["value"]
    assert query["value_float"] == pytest.approx(1 - 2 / 2.718281828459045)


# --- logarithmic invariants -----------------------------------------------------------------------------------

YULE_SIMON = example("yule_simon_urn")
YULE_SIMON_INVARIANT = "-log(1-red) + stop*(-log(1-red) + log(1-red)/red + 1)"


@pytest.mark.parametrize("engine", ENGINES_THAT_INTEGRATE)
def test_yule_simon_urn_gets_an_upper_bound(engine):
    # [red/(red+1)] = 1 - 1/(red+1) is an operator; the invariant has infinite mass (Ex[iterations] = ∞), so
    # upper_bound_by_superinvariant gives an upper bound; its series converges on the open unit polydisc (log(1 - red) has radius 1)
    result = _run(YULE_SIMON.read_text(), engine, _occupation_invariant(YULE_SIMON_INVARIANT))
    loop = result["loops"][0]
    assert loop["kind"] == Bound.UPPER
    certificate = loop["certificates"][0]
    assert certificate["nonnegative"] is True and certificate["finite_mass"] is False
    assert certificate["series_identity"] == "converges on the open unit polydisc"
    for query, value in zip(result["queries"][:3], ["1/2", "1/6", "1/12"]):
        assert query["bound"] == Bound.UPPER and _equal(query["upper"], value)
    # Ex[red] = ∞ is a valid (trivial) upper bound on every engine (#371): GiNaC hits log(0) when it substitutes
    # red = 1 and falls back on the limit from below, like at a pole
    assert result["status"] == "ok", result["error"]
    expectation = result["queries"][3]
    assert expectation["kind"] == "expectation"
    assert expectation["bound"] == Bound.UPPER and expectation["upper"] == "∞"
    assert result["bounds"]["kind"] == Bound.UPPER
    assert result["distribution"] is not None and result["distribution"]["closed_form"]
    assert not any("Undefined" in warning for warning in result["warnings"])


def test_counter_operators_do_not_parse_latex_output():
    # `str` of a SymPy generating function is LaTeX while `use_latex` is active; the operators read the
    # engine's expression instead (#445)
    source = "k: nat = poisson(1);\nx: nat = bernoulli(1/(k + 1));\nquery Pr[x == 1];\n"
    config = ForwardAnalysisConfig(engine=ForwardAnalysisConfig.Engine.SYMPY, use_latex=True)
    session = AnalysisSession(parse_program(source, "ppy"), source=source, config=config,
                              decisions={}, capture_output=True)
    result = session.run().to_json()
    assert result["status"] == "ok", result.get("error")
    assert result["queries"][0]["bound"] == Bound.EXACT
    assert _equal(result["queries"][0]["value"], 1 - sympy.exp(-1))
