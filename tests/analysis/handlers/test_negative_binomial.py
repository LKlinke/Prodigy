"""
The built-in distribution ``negative_binomial(r, p)`` (issue #174): the number of failures before the
``r``-th success, i.e. the sum of ``r`` independent samples of ``geometric(p)``, on every engine.
 Arguments the analysis cannot handle soundly are rejected by the type checker.
"""

import pytest
import sympy

from tests.analysis.semantics import output_measures
from prodigy.analysis.config import ForwardAnalysisConfig
from prodigy.analysis.loop_strategies import Bound
from tests.values_as_sympy import sym
from prodigy.analysis.session import AnalysisSession
from prodigy.distribution.gf.sympy.engine import SympyGF
from prodigy.distribution.measure import function_of
from prodigy.language import FunctionCallExpr, NatLitExpr, RealLitExpr, parse_program
from prodigy.language.check import CheckFail
from prodigy.language.compiler import compile_program
from prodigy.language.ppy_printer import program_to_ppy
from tests.distribution.engines import ENGINES
from tests.examples.catalog import example

EXAMPLE = example("high_risk_policyholder")


def _run(source: str, engine: ForwardAnalysisConfig.Engine, syntax: str = "ppy"):
    program = compile_program(source, syntax=syntax)
    assert not isinstance(program, CheckFail), program
    config = ForwardAnalysisConfig(engine=engine)
    with config.activate():
        result, error_prob = output_measures(program, config.factory.one(*program.variables.keys()), config)
        assert error_prob.is_literally_zero()
        return result, config.factory


@pytest.mark.parametrize("engine", ENGINES)
@pytest.mark.parametrize("r, p", [(0, "1/2"), (1, "1/3"), (2, "1/2"), (3, "1/3"), (2, "0.25"), (2, "1")])
def test_equals_iid_geometric(engine, r, p):
    negative_binomial, factory = _run(f"x: nat; y: nat; y = 1; x = negative_binomial({r}, {p});", engine)
    iid, _ = _run(f"x: nat; y: nat; y = 1; x = iid(geometric({p}), {r});", engine)
    assert negative_binomial == iid
    expected = factory.parse(f"y * (({p}) / (1 - (1 - ({p})) * x))^{r}", "x", "y")
    assert function_of(negative_binomial, "a test").is_equal(expected).proven


@pytest.mark.parametrize("engine", ENGINES)
def test_one_success_is_geometric(engine):
    negative_binomial, _ = _run("""x: nat;
x = negative_binomial(1, 1/3);""", engine)
    geometric, _ = _run("""x: nat;
x = geometric(1/3);""", engine)
    assert negative_binomial == geometric


@pytest.mark.parametrize("engine", ENGINES)
def test_inside_iid(engine):
    """The sum of two samples of NB(2, p) is NB(4, p)."""
    twice, _ = _run("""x: nat;
x = iid(negative_binomial(2, 1/2), 2);""", engine)
    once, _ = _run("""x: nat;
x = negative_binomial(4, 1/2);""", engine)
    assert twice == once


@pytest.mark.parametrize("engine", ENGINES)
@pytest.mark.parametrize("r, p", [(1, sympy.Rational(1, 2)), (3, sympy.Rational(1, 3)), (5, sympy.Rational(3, 4))])
def test_mean(engine, r, p):
    result, _ = _run(f"x: nat; x = negative_binomial({r}, {p});", engine)
    with ForwardAnalysisConfig(engine=engine).activate():
        mean = result.integral("x")
    assert sym(mean) == r * (1 - p) / p


@pytest.mark.parametrize("engine", ENGINES)
def test_parametric_success_probability(engine):
    result, factory = _run("""x: nat;
param q: real;
x = negative_binomial(2, q);""", engine)
    expected = factory.parse("(q / (1 - (1 - q) * x))^2", "x").with_parameters("q")
    assert function_of(result, "a test").is_equal(expected).proven
    with ForwardAnalysisConfig(engine=engine).activate():
        mean = sym(result.integral("x"))
    q = sympy.Symbol("q")
    mean = mean.subs({s: sympy.Symbol(s.name) for s in mean.free_symbols})
    assert sympy.simplify(mean - 2 * (1 - q) / q) == 0


def test_factory_validates_its_arguments():
    geometric = SympyGF.geometric("x", "1/2")
    assert SympyGF.negative_binomial("x", 2, "1/2").is_equal(geometric * geometric).proven
    with pytest.raises(ValueError, match="must be in"):
        SympyGF.negative_binomial("x", 2, "3/2")
    with pytest.raises(ValueError, match="must be in"):
        SympyGF.negative_binomial("x", 2, "0")
    with pytest.raises(ValueError, match="natural number"):
        SympyGF.negative_binomial("x", "1/2", "1/2")


@pytest.mark.parametrize("source", [
    """x: nat;
x = negative_binomial(2, 1/2);""",
    "x: nat;\nx = negative_binomial(2, 1/2);\n",
])
def test_parsing(source):
    program = parse_program(source, "ppy")
    assert program.instructions[0].rhs == FunctionCallExpr(
        "negative_binomial", ([NatLitExpr(2), RealLitExpr("1/2")], {}))


def test_printing_and_conversion():
    program = parse_program("""x: nat;
x = negative_binomial(2, 1/2);""")
    printed = program_to_ppy(program)
    assert "x = negative_binomial(2, 1/2);" in printed
    assert parse_program(printed, "ppy").instructions == program.instructions
    assert "x = negative_binomial(3, 0.25);" in program_to_ppy(parse_program("""x: nat;
x = negative_binomial(3, 0.25);
"""))


@pytest.mark.parametrize("source", [
    "def negative_binomial(a: nat) -> nat {\n    return a;\n}\nx: nat;\n",
    "def negative_binomial() -> nat { return 1; }\nx: nat;\n",
])
def test_name_is_reserved_for_functions(source):
    with pytest.raises(SyntaxError, match="'negative_binomial' is a built-in distribution and cannot be redefined"):
        parse_program(source, "ppy")


@pytest.mark.parametrize("source, message", [
    ("""x: nat;
param n: nat;
x = negative_binomial(n, 1/2);""", "must be a natural number"),
    ("""x: nat;
y: nat;
x = negative_binomial(y, 1/2);""", "must be a natural number"),
    ("""x: nat;
x = negative_binomial(1 + 1, 1/2);""", "must be a natural number"),
    ("""x: nat;
x = negative_binomial(0.5, 1/2);""", "must be a natural number"),
    ("""x: nat;
x = negative_binomial(2, 0);""", "must be in (0, 1]"),
    ("""x: nat;
x = negative_binomial(2, 3/2);""", "must be in (0, 1]"),
    ("""x: nat;
x = negative_binomial(2, 1 - 3/2);""", "must be in (0, 1]"),
    ("""x: nat;
x = negative_binomial(2, 2);""", "must be in (0, 1]"),
    ("""x: nat;
x = negative_binomial(2);""", "Too few parameters"),
    ("""x: nat;
x = negative_binomial(2, 1/2, 1/2);""", "Too many parameters"),
])
def test_rejected_arguments(source, message):
    result = compile_program(source)
    assert isinstance(result, CheckFail)
    assert message in result.message


def test_constants_are_substituted():
    program = compile_program("x: nat;\nconst R = 2;\nx = negative_binomial(R, 1/2);\n", syntax="ppy")
    assert not isinstance(program, CheckFail), program


@pytest.mark.parametrize("engine", ENGINES)
def test_high_risk_policyholder_example(engine):
    source = EXAMPLE.read_text(encoding="utf-8")
    assert "negative_binomial" in source
    config = ForwardAnalysisConfig(engine=engine)
    session = AnalysisSession(parse_program(source, "ppy"), source=source, config=config,
                              decisions={}, capture_output=True)
    result = session.run().to_json()
    assert result["status"] == "ok", result["error"]
    assert result["bounds"]["kind"] == Bound.EXACT
    (query,) = result["queries"]
    assert sym(query["value"]) == sympy.Rational(2, 11)
