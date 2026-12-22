"""
``x = unif(0, n)`` for a program variable n with infinitely many values (#385), computed with the operator
``1/(θ + 1)`` in n (``Distribution.sample``, :mod:`prodigy.distribution.gf.weighting`). The example
``uniform_geometric_bound`` is also compared against the simulator
(``tests/simulation/test_examples.py``).
"""

import pytest
import sympy

from tests.analysis.semantics import output_measures
from prodigy.analysis.config import ForwardAnalysisConfig
from tests.values_as_sympy import sym
from prodigy.analysis.session import AnalysisSession
from prodigy.distribution.gf.rules.equality import decide_equal, sympify_distribution
from prodigy.distribution.measure import function_of
from prodigy.language import Program, parse_program
from prodigy.language.compiler import compile_program
from prodigy.language.ppy_parser import parse_ppy_expr
from tests.distribution.engines import ENGINES, skip_unless_installed
from tests.examples.catalog import example

EXAMPLE = example("uniform_geometric_bound")

n, x, y = sympy.symbols("n x y")


def _measure(source: str, engine):
    program = compile_program(source, syntax="ppy")
    assert isinstance(program, Program), program
    config = ForwardAnalysisConfig(engine=engine, normalize=False)
    with config.activate():
        result, _ = output_measures(program, config.factory.parse("1"), config)
    return result, config


def _distribution(source: str, engine):
    result, config = _measure(source, engine)
    return function_of(result, "a test"), config


def _session(source: str, engine):
    config = ForwardAnalysisConfig(engine=engine)
    session = AnalysisSession(parse_program(source, "ppy"), source=source, config=config,
                              decisions={}, capture_output=True)
    return session.run().to_json()


def _equal(value, expected) -> bool:
    parsed = sym(value)
    parsed = parsed.xreplace({s: sympy.Symbol(s.name) for s in parsed.free_symbols})  # without assumptions
    return decide_equal(parsed, sympy.S(expected)) is True


def _coefficients(expr: sympy.Expr, order: int) -> dict:
    """The coefficients of n^k x^j (k < order) of the power series of ``expr``."""
    series = sympy.series(expr, n, 0, order).removeO()
    return {(k, j): sympy.nsimplify(sympy.series(series.coeff(n, k), x, 0, order).removeO().coeff(x, j))
            for k in range(order) for j in range(order)}


@pytest.mark.parametrize("engine", ENGINES)
@pytest.mark.parametrize("prefix", [
    pytest.param("n: nat = unif(0, 3);\nx: nat = 0;\n", id="uniform"),
    pytest.param("n: nat = binomial(4, 1/3);\ny: nat = bernoulli(1/4);\nx: nat = 0;\n",
                 id="binomial-and-other-variable"),
    pytest.param("n: nat = unif(1, 2);\nx: nat = 5;\n", id="x-assigned-before"),
])
def test_finite_bound_agrees_with_the_case_split(engine, prefix):
    before, config = _distribution(prefix, engine)
    split, _ = _distribution(prefix + "x = unif(0, n);", engine)
    with config.activate():
        # the operator itself, which `sample` uses only for infinitely many values of n
        operator = before._uniform_up_to("x", "n", "unif(0, n)")  # pylint: disable=protected-access
    assert operator.variables == split.variables
    assert decide_equal(sympify_distribution(operator), sympify_distribution(split)) is True


@pytest.mark.parametrize("engine", ENGINES)
@pytest.mark.parametrize("generating_function, expected", [
    # the second-order PGF of n (the uninitialised input of an equivalence check)
    pytest.param("1/(1-n)", (sympy.log(1 - x * n) - sympy.log(1 - n)) / (n * (1 - x)), id="sum-of-powers"),
    # geometric(1/2)
    pytest.param("1/(2-n)", (sympy.log(2 - x * n) - sympy.log(2 - n)) / (n * (1 - x)), id="geometric"),
])
def test_infinite_bound_has_the_closed_form(engine, generating_function, expected):
    config = ForwardAnalysisConfig(engine=engine)
    with config.activate():
        result = config.factory.parse(generating_function, "n", "x").sample("x", parse_ppy_expr("unif(0, n)"))
    computed = sympify_distribution(result)
    assert decide_equal(computed, expected) is True
    # term by term: n^k (1 + x + … + x^k)/(k + 1) times the coefficient of n^k
    weights = _coefficients(sympy.S(generating_function).subs(sympy.Symbol("n"), n), 5)
    for (k, j), coefficient in _coefficients(computed, 5).items():
        assert coefficient == (weights[(k, 0)] / (k + 1) if j <= k else 0), (k, j)


@pytest.mark.parametrize("engine", ENGINES)
def test_poisson_bound_with_another_variable(engine):
    # the integral of an exponential polynomial is given by a formula; y stays untouched
    result, _ = _distribution("n: nat = poisson(2);\ny: nat = geometric(1/3);\nx: nat = unif(0, n);", engine)
    expected = (sympy.exp(2 * n) - sympy.exp(2 * n * x)) * sympy.exp(-2) / (2 * n * (1 - x) * (3 - 2 * y))
    assert decide_equal(sympify_distribution(result), expected) is True


@pytest.mark.parametrize("engine", ENGINES)
def test_the_example_is_exact(engine):
    result = _session(EXAMPLE.read_text(encoding="utf-8"), engine)
    assert result["status"] == "ok", result.get("error")
    expected = [sympy.log(2), sympy.log(2) - sympy.Rational(1, 2), sympy.Rational(1, 2), sympy.Rational(1, 24)]
    for query, value in zip(result["queries"], expected, strict=True):
        assert query["bound"] == "exact"
        assert _equal(query["value"], value), (query["value"], value)


@pytest.mark.parametrize("engine", ENGINES)
def test_bound_zero_gives_zero(engine):
    # unif(0, 0) is x = 0: the division by n is exact at the term n^0 (a removable singularity of the closed form)
    source = ("n: nat = geometric(1/2);\nx: nat = unif(0, n);\n"
              "query Pr[n == 0 and x == 0];\nquery Pr[n == 0 and x == 1];\nquery Pr[n == 0];")
    result = _session(source, engine)
    assert result["status"] == "ok", result.get("error")
    for query, value in zip(result["queries"], ["1/2", "0", "1/2"], strict=True):
        assert query["bound"] == "exact"
        assert _equal(query["value"], value), (query["value"], value)


# The closed form has a removable singularity at x = 1; both engines compute the value there (GiNaC from
# prodigy-ppl-ginac 0.1.0 on, LKlinke/prodigy-ginac-bindings#24).
@pytest.mark.parametrize("engine", ENGINES)
def test_marginal_of_the_bound_is_unchanged(engine):
    result, config = _measure("n: nat = geometric(1/2);\nx: nat = unif(0, n);", engine)
    with config.activate():
        marginal = function_of(result.marginal("n"), "a test")
    assert decide_equal(sympify_distribution(marginal), 1 / (2 - n)) is True


@pytest.mark.parametrize("engine", ENGINES)
def test_assignment_to_the_uniform_variable(engine):
    result, _ = _distribution("n: nat = geometric(1/2);\nx: nat = unif(0, n);\nx = 0;", engine)
    assert decide_equal(sympify_distribution(result), 1 / (2 - n)) is True


@pytest.mark.parametrize("engine", ENGINES)
@pytest.mark.parametrize("source, message", [
    pytest.param("x: nat = unif(1, n);", "other bounds", id="lower-bound-1"),
    pytest.param("x: nat = unif(0, n + 1);", "other bounds", id="affine-upper-bound"),
    pytest.param("x: nat = unif(n, n);", "other bounds", id="variable-lower-bound"),
    pytest.param("n = unif(0, n);", "its own upper bound", id="own-bound"),
])
def test_other_forms_are_not_implemented(engine, source, message):
    with pytest.raises(NotImplementedError, match=message):
        _distribution("n: nat = geometric(1/2);\n" + source, engine)


WITH_A_PARAMETER = "param p: real;\nn: nat = geometric(p);\nx: nat = unif(0, n);"


def test_sympy_does_not_integrate_with_parameters():
    # with a parameter, SymPy's integrate is not used (it can take very long): no result instead of a guess
    with pytest.raises(NotImplementedError, match="needs the integral from 0"):
        _distribution(WITH_A_PARAMETER, ForwardAnalysisConfig.Engine.SYMPY)


def test_ginac_integrates_with_parameters():
    # the bindings integrate p/(1 - (1 - p)·n) symbolically in p (and check the antiderivative): engines may differ
    # in what they integrate, never in a value
    engine = ForwardAnalysisConfig.Engine.GINAC
    skip_unless_installed(engine)
    result, config = _measure(WITH_A_PARAMETER, engine)
    p = sympy.Symbol("p")
    with config.activate():
        marginal = function_of(result.marginal("n"), "a test")
        expected = p * (sympy.log(1 - (1 - p) * n) - sympy.log(1 - (1 - p) * x * n)) / ((1 - p) * (x - 1) * n)
        assert decide_equal(sympify_distribution(function_of(result, "a test")), expected) is True
    assert decide_equal(sympify_distribution(marginal), p / (1 - (1 - p) * n)) is True
