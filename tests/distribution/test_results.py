"""Results as expressions of the language (#572 PR 7b): ``to_expression`` and ``from_expression`` of both engines,
the statement for what the language cannot write, and the printing pipeline (canonical form, normal form,
``.ppy`` printer) that prints the same text on both engines."""
import pytest
import sympy

from prodigy.distribution.gf.sympy.expressions import sympy_to_expression
from prodigy.distribution.printing import print_distribution, print_result, printing_engine
from prodigy.distribution.result import NOT_REPRESENTABLE, NotRepresentable
from prodigy.language import NatLitExpr, RealLitExpr
from prodigy.language.normal_form import normal_form
from prodigy.language.ppy_parser import parse_ppy_expr
from prodigy.language.ppy_printer import expr_to_ppy
from tests.distribution.engines import FACTORY_FUNCTIONS, symbolic

NODES = [
    "x / 2 + x ** 2 / 2",  # sums, products, quotients, powers of a variable
    "1 - p + p * x",  # a parameter
    "(1 - x) / (4 - 4 * x + x ** 2)",
    "exp(x - 1)",
    "log(1 - x / 2)",
    "sqrt(1 - x ** 2)",
    "sin(x)",
    "cos(x)",
    "tan(x)",
    "pi * x / 4",
    "x ** (1/2)",
    "-x / 3 + 4/3",
]


@pytest.mark.parametrize("text", NODES)
def test_to_expression_round_trips(factory, text):
    # from_expression and to_expression are inverse up to the value: no text and no SymPy in between
    dist = factory.from_expression(parse_ppy_expr(text), "x")
    result = dist.to_expression()
    assert not isinstance(result, NotRepresentable), result
    assert sympy.simplify(symbolic(result) - symbolic(parse_ppy_expr(text))) == 0
    again = factory.from_expression(result, "x").to_expression()
    assert normal_form(again) == normal_form(result)


def _lacking(factory):
    """A closed form of the engine with a function that the language lacks."""
    return factory.from_expr("Li2(x)" if factory.__name__ == "GinacGF" else "polylog(2, x)", "x")


def test_what_the_language_lacks_is_named(factory):
    result = _lacking(factory).to_expression()
    assert isinstance(result, NotRepresentable)
    assert result.construct in ("Li2", "polylog")
    assert str(result) == f"{NOT_REPRESENTABLE}: {result.construct}"
    with printing_engine(factory):
        assert print_distribution(_lacking(factory)).text == str(result)


def test_a_float_is_never_an_exact_result():
    # from_expr makes the floats of its text rational; a float that an engine computes is named
    x = sympy.Symbol("x")
    assert sympy_to_expression(sympy.Float(1.5) * x, frozenset({"x"})) == NotRepresentable("float")
    pytest.importorskip("prodigy_ginac")
    # pylint: disable-next=import-outside-toplevel
    from prodigy.distribution.gf.ginac.engine import tree_result
    assert tree_result(("mul", [("symbol", "x"), ("float", "1.5")]), frozenset({"x"})) == NotRepresentable("float")


def test_pi_is_a_constant_unless_a_name(factory):
    assert expr_to_ppy(normal_form(factory.from_expr("pi*x/4", "x").to_expression())) == "pi * x / 4"
    # a variable pi is the variable
    assert expr_to_ppy(normal_form(factory.from_expr("pi*x/4", "x", "pi").to_expression())) == "pi * x / 4"


def test_the_constant_pi_beside_a_name_pi_is_not_representable():
    # the program's name pi hides the constant, so the language cannot write a value with both (GiNaC's Pi is
    # always the constant and cannot be a parameter: #594)
    name = sympy.Symbol("pi")
    assert sympy_to_expression(sympy.pi * name, frozenset({"pi"})) == NotRepresentable(
        "pi (the program declares a name pi)")


@pytest.mark.parametrize("text", ["(1-x)/(4-4*x+x^2)", "x/2 + x^2/2", "(1-p)/(1-p*x)", "exp(x - 1)"])
def test_printing_is_the_same_on_both_engines(factory, text):
    texts = set()
    for engine in (make() for make in FACTORY_FUNCTIONS):
        with printing_engine(engine):
            texts.add(print_distribution(engine.from_expr(text, "x")).text)
    assert len(texts) == 1, texts
    with printing_engine(factory):
        printed = print_distribution(factory.from_expr(text, "x"))
    assert printed.text in texts and printed.latex


def test_numbers_print_exactly_with_an_approximation(factory):
    with printing_engine(factory):
        printed = print_result(factory.from_expr("x/3 + 2*x^2/3", "x").mass_of("x == 1"))
    assert printed.text == "1/3"
    assert printed.approx == pytest.approx(1 / 3)
    assert printed.latex == "\\frac{1}{3}"


def test_infinity_and_undefined_values(factory):
    with printing_engine(factory):
        assert print_result(RealLitExpr.infinity()).text == "∞"
        assert print_result(NatLitExpr(0)).text == "0"
    assert NotRepresentable("nan").undefined
    assert NotRepresentable("complex infinity").undefined
    assert not NotRepresentable("polylog").undefined


def test_a_real_value_with_roots_of_unity_is_written_in_real_form():
    # option A of #572 PR 7b: the imaginary part is proven 0, then the real part is the result
    x = sympy.Symbol("x")
    root = sympy.exp(2 * sympy.pi * sympy.I / 3)
    assert expr_to_ppy(normal_form(sympy_to_expression(root + sympy.conjugate(root)))) == "-1"
    assert expr_to_ppy(normal_form(sympy_to_expression((root + sympy.conjugate(root)) * x / 3,
                                                       frozenset({"x"})))) == "-(x / 3)"
    real = sympy_to_expression(sympy.exp(root) + sympy.exp(sympy.conjugate(root)))
    assert not isinstance(real, NotRepresentable)
    assert sympy.N(symbolic(real) - 2 * sympy.exp(-sympy.Rational(1, 2)) * sympy.cos(sympy.sqrt(3) / 2), 30) == 0


@pytest.mark.parametrize("value", [
    sympy.exp(2 * sympy.pi * sympy.I / 3) * sympy.Symbol("x"),  # complex for every real x but 0
    sympy.sqrt(2) * sympy.I,
    sympy.Integer(-1) ** sympy.Rational(2, 3),  # the principal value, a root of unity
    sympy.Integer(-8) ** sympy.Rational(1, 3),
])
def test_a_complex_value_stays_not_representable(value):
    assert sympy_to_expression(value, frozenset({"x"})) == NotRepresentable("complex number")


def test_a_negative_number_to_a_fractional_power_is_complex():
    # the engines' principal value, never a real power of the language
    assert NotRepresentable("complex number") == sympy_to_expression(sympy.Integer(-1) ** sympy.Rational(1, 3)
                                                                     + sympy.Integer(-1) ** sympy.Rational(2, 3))
    # a real sum of such powers is written in real form
    assert expr_to_ppy(normal_form(sympy_to_expression(sympy.Integer(-1) ** sympy.Rational(1, 3)
                                                       - sympy.Integer(-1) ** sympy.Rational(2, 3)))) == "1"


@pytest.mark.parametrize("modulus", [3, 4, 5])
def test_poisson_modulo_n_is_written_in_real_form_on_both_engines(factory, modulus):
    # each residue class of a Poisson draw: the engines write its mass with roots of unity, the result is real
    gf = factory.from_expr("exp(l*(x-1))", "x")
    for residue in range(modulus):
        part = gf.filter(parse_ppy_expr(f"x % {modulus} == {residue}"))
        mass = part.mass()
        assert not isinstance(mass, NotRepresentable)
        exact = sum(sympy.exp(-sympy.Symbol("l")) * sympy.Symbol("l") ** k / sympy.factorial(k)
                    for k in range(residue, 80, modulus))
        point = {sympy.Symbol("l"): sympy.Rational(7, 3)}
        assert abs(sympy.N(symbolic(mass).xreplace(point) - exact.xreplace(point), 40)) < 1e-30
        assert not isinstance(part.to_expression(), NotRepresentable)


def test_ginac_keeps_a_complex_value_not_representable():
    pytest.importorskip("prodigy_ginac")
    # pylint: disable=import-outside-toplevel
    from prodigy.distribution.gf.ginac.engine import GinacGF
    assert GinacGF.result_of_text("exp(I*l)", {"l"}) == NotRepresentable("complex number")
    assert expr_to_ppy(normal_form(GinacGF.result_of_text("exp(2/3*I*Pi) + exp(-2/3*I*Pi)"))) == "-1"
