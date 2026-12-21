"""
The positivity rules of ``prodigy.distribution.gf.rules.positivity`` and ``nonneg_by_construction`` are three-valued and
sound (#295): ``True`` only if every coefficient of the power series in the program variables is proven non-negative,
``False`` only if a coefficient is proven negative, ``None`` otherwise. Program parameters are real coefficients,
never series variables; ``1/(1 - p)`` is negative for ``p = 3``. Sums of terms that are non-negative by construction
are recognised before they are combined over a common denominator (#297). How the synthesis strategies use the rules
is tested in ``tests/analysis/test_synthesis_positivity_rule.py``.
"""
import pytest
import sympy

from prodigy.distribution.gf.rules import obligations
from prodigy.distribution.gf.sympy.engine import SympyGF
from prodigy.distribution.gf.rules.coefficient_signs import nonneg_by_construction
from prodigy.distribution.gf.rules.positivity.dominant_root_rejection import DominantRootHeuristic
from prodigy.distribution.gf.rules.positivity.heuristics_factory import PositivityHeuristics
from prodigy.distribution.gf.rules.positivity.individual_sum_terms import SumPositivity
from prodigy.distribution.gf.rules.positivity.iterate_terms import IterateTermsHeuristic
from prodigy.distribution.gf.rules.positivity.logical import (
    AndHeuristic, NotHeuristic, OrHeuristic)
from prodigy.distribution.gf.rules.positivity.polynomial_positivity import (
    FinitePolynomialPositivity)
from prodigy.distribution.gf.rules.positivity.positivity import PositivityHeuristic
from prodigy.distribution.gf.rules.positivity.rational_function import RationalFunctionDenomSign, \
    SingleRationalFunction

VARIABLES = ["x", "y", "t"]


def _leaf_heuristics(factory):
    return [
        RationalFunctionDenomSign(factory, variables=VARIABLES),
        SingleRationalFunction(variables=VARIABLES),
        SumPositivity(SingleRationalFunction(variables=VARIABLES)),
    ]


class _Fixed(PositivityHeuristic):
    """Always gives the same verdict."""

    def __init__(self, verdict):
        super().__init__()
        self.verdict = verdict

    def _is_positive(self, f):
        return self.verdict


# -- parameters are coefficients, not series variables (#295) -----------------------------------------------

@pytest.mark.parametrize("function", ["1/(1 - p)", "x/(2 - p)", "p*x/(1 - x)", "1/(1 - p*x)", "x/(1 - x - p)",
                                      "(1 - p)/(1 - x)"])
def test_a_parameter_of_unknown_sign_is_not_decided(factory, function):
    for heuristic in _leaf_heuristics(factory):
        assert heuristic.is_positive(function) is None, heuristic
    assert nonneg_by_construction(function, VARIABLES) is False


@pytest.mark.parametrize("function", ["p^2*x/(1 - x)", "(p^2 + 1)/(2 - x)", "x/(1 + p^2 - x)", "p^2 + x*y"])
def test_a_sign_that_holds_for_every_real_parameter_is_used(factory, function):
    for heuristic in _leaf_heuristics(factory):
        assert heuristic.is_positive(function) is True, heuristic
    assert nonneg_by_construction(function, VARIABLES) is True


@pytest.mark.parametrize("function, expected", [
    ("0", True), ("3*x^2 + y", True), ("x - 1", False), ("p*x", None), ("p^2*x + 1", True), ("-p^2 - 1", False),
    ("x - p*y", None), ("x - y + p*t", False),
])
def test_polynomial(function, expected):
    assert FinitePolynomialPositivity(variables=VARIABLES).is_positive(function) is expected


def test_single_rational_function_needs_a_proven_numerator():
    # the numerator p*x was only "not negative" (undecided); it was taken as non-negative
    assert SingleRationalFunction(variables=VARIABLES).is_positive("p*x/(1 - x)") is None
    assert SingleRationalFunction(variables=VARIABLES).is_positive("0") is True


@pytest.mark.parametrize("function, expected", [
    ("1 + x + x^2", True), ("1 - x", False), ("0", True),
    # with x as series variable, 1 - p is a constant of unknown sign; p as a variable gave "negative"
    ("1 - p", None), ("(1 - p)*x + p^2", None), ("1 - p^2 - x", False),
    ("1/(1 - x)", None),
])
def test_iterate_terms(factory, function, expected):
    heuristic = IterateTermsHeuristic(factory, variables=["x"])
    assert heuristic.is_positive(function) is expected


def test_dominant_root_refutes_only_by_pringsheim():
    heuristic = DominantRootHeuristic(variables=["x"])
    assert heuristic.is_positive("1/(1 + x^2)") is False
    assert heuristic.is_positive("1/(1 - x)") is None
    assert heuristic.is_positive("1/x") is None
    assert heuristic.is_positive("1/(1 - p)") is None  # a parameter: cannot decide (it used to raise)


def test_dominant_root_is_conservative_outside_its_preconditions():
    heuristic = DominantRootHeuristic(variables=["x"])
    assert heuristic.is_positive("1/(1 - x + x^2)") is False      # complex dominant roots: eventually negative
    assert heuristic.is_positive("1/(1 - x/2)") is None           # positive real dominant root
    assert heuristic.is_positive("1/(1 + x)") is None             # real dominant root (negative): not decided
    assert heuristic.is_positive("1/(1 - x^3)") is None           # moduli tie: undecided
    assert heuristic.is_positive("1/(1 - p*x + x^2)") is None     # a parameter
    assert heuristic.is_positive("x*y/(1 - x*y + x^2*y^2)") is None  # two variables
    assert heuristic.is_positive("1/(1.0 - x + x^2)") is None      # floating point
    assert heuristic.is_positive("1") is None or heuristic.is_positive("1") is True  # no variable: no crash


# -- combining heuristics ---------------------------------------------------------------------------------------

@pytest.mark.parametrize("verdicts, expected", [
    ((True, True), True), ((True, None), None), ((None, None), None), ((None, False), False), ((True, False), False),
])
def test_and_is_three_valued(verdicts, expected):
    # AndHeuristic returned False ("negative coefficient") when one of them was undecided
    assert AndHeuristic(None, *map(_Fixed, verdicts)).is_positive("x") is expected
    assert PositivityHeuristics.create(PositivityHeuristics.AND, None, *map(_Fixed, verdicts)) \
        .is_positive("x") is expected


@pytest.mark.parametrize("verdicts, expected", [
    ((None, True), True), ((None, None), None), ((False, None), False),
])
def test_or_takes_the_first_decided_verdict(verdicts, expected):
    assert OrHeuristic(None, *map(_Fixed, verdicts)).is_positive("x") is expected


def test_not_refutes_by_the_negation_only():
    polynomial = FinitePolynomialPositivity(variables=VARIABLES)
    heuristic = NotHeuristic(polynomial)
    # inverting the verdict on f called every non-negative function negative
    assert heuristic.is_positive("1 + x") is None
    assert heuristic.is_positive("x - y") is None
    assert heuristic.is_positive("-1 - x") is False
    assert heuristic.is_positive("0") is True
    assert NotHeuristic(_Fixed(True)).is_positive("x") is False


# -- sums that are non-negative by construction (#297) ----------------------------------------------------------

@pytest.mark.parametrize("function", [
    "5/(2 - x) + t*(1/2 + x^5/2)",
    # the same function as GiNaC writes it, over a common denominator
    "-1/2*(-2+x)^(-1)*(10+2*t*x^5-t*x^6+2*t-t*x)",
    "t*(x**5/2 + 1/2) + 5/(2 - x)",
    "(1 - x^2)/(1 - x)",
    "x*y/(1 - 9/50*(x + y))*(1 + t/10)",
    "(50 - 9*x)^(-2)",
    "(1/(2 - x))^3 + y",
    "(2 + 2*x - x^2)/((1 - x/2)*(1 - y/3))",
])
def test_non_negative_by_construction(function):
    assert nonneg_by_construction(function, VARIABLES) is True
    assert obligations.decide_nonneg(SympyGF.from_expr(function, *VARIABLES), VARIABLES).proven
    assert RationalFunctionDenomSign(None, variables=VARIABLES).is_positive(function) is True


@pytest.mark.parametrize("function", [
    "1/(1 + x)", "x - x^2", "1/(2*x - 1)", "1/x", "(1 - x)/(1 - y)", "1/(2 - x) - 1/(3 - y)", "sqrt(1 - x)",
    "5/(2 - x) - t",
])
def test_not_non_negative_by_construction(function):
    assert nonneg_by_construction(function, VARIABLES) is False
    assert RationalFunctionDenomSign(None, variables=VARIABLES).is_positive(function) is None


# -- parameters of the caller ------------------------------------------------------------------------------

def test_parameter_assumptions_of_the_caller_are_kept():
    # input distributions hand a nat parameter over as a non-negative integer symbol
    n = sympy.Symbol("n", integer=True, nonnegative=True)
    x = sympy.Symbol("x")
    assert nonneg_by_construction(n * x / (2 - x), ["x"]) is True
    assert nonneg_by_construction(sympy.Symbol("p") * x / (2 - x), ["x"]) is False
    assert nonneg_by_construction(x / (n + 1 - x), ["x"]) is True
