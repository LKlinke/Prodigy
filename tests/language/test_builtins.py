"""The mathematical functions and the constant `pi` of the expression language (decision 18 of
`docs/source/design-measure.md`, #572 PR 7a): parsing, the rule that a declaration wins, types, printing, engine
text, and that the analysis answers "not implemented" for them."""
import pytest
import sympy

from prodigy.analysis.config import ForwardAnalysisConfig
from prodigy.analysis.session import AnalysisSession
from prodigy.distribution.engine_text import parse_engine_text
from prodigy.distribution.gf.sympy.expressions import _parse_to_sympy
from prodigy.language import (BinopExpr, Constant, ConstantExpr, MathCallExpr, MathFunction, NatType, RealType,
                              VarExpr, get_type, parse_program)
from prodigy.language.builtins import MATH_FUNCTION_NAMES, first_builtin
from prodigy.language.check import CheckFail, check_program
from prodigy.language.engine_text import to_engine_text
from prodigy.language.expression_allowlist import MATH_FUNCTIONS
from prodigy.language.ppy_errors import PpySyntaxError
from prodigy.language.ppy_parser import parse_ppy, parse_ppy_expr
from prodigy.language.ppy_printer import expr_to_ppy, program_to_ppy
from prodigy.simulator import UnsupportedConstruct, simulate

UNARY = sorted(name for name in MATH_FUNCTION_NAMES if name not in ("min", "max"))
PI = ConstantExpr(Constant.PI)


def _expression(program, source_name="x"):
    """The right-hand side of the last assignment to ``source_name``."""
    return [instr for instr in program.instructions if getattr(instr, "lhs", None) == source_name][-1].rhs


def test_the_functions_are_those_of_the_allowlist_and_min_max():
    assert MATH_FUNCTION_NAMES == MATH_FUNCTIONS | {"min", "max"}


@pytest.mark.parametrize("name", UNARY)
def test_unary_function_call_is_resolved(name):
    expr = parse_ppy_expr(f"{name}(x + 1)")
    assert expr == MathCallExpr(MathFunction.named(name), [parse_ppy_expr("x + 1")])


@pytest.mark.parametrize("name", ["min", "max"])
def test_extremum_takes_two_or_more_arguments(name):
    assert parse_ppy_expr(f"{name}(x, 3, y)").arguments == [VarExpr("x"), parse_ppy_expr("3"), VarExpr("y")]
    with pytest.raises(PpySyntaxError, match="two or more arguments"):
        parse_ppy(f"x: nat; x = {name}(x);")


@pytest.mark.parametrize("source, message", [
    ("x: nat; {x = 1;} [exp(1, 2)] {x = 0;}", "'exp' takes one argument, got 2"),
    ("x: nat; {x = 1;} [sqrt()] {x = 0;}", "'sqrt' takes one argument, got 0"),
    ("x: nat; {x = 1;} [log(a = 2)] {x = 0;}", "'log' takes no named arguments"),
])
def test_wrong_arguments_are_syntax_errors_at_the_call(source, message):
    with pytest.raises(PpySyntaxError, match=message) as info:
        parse_ppy(source)
    assert info.value.line == 1


def test_pi_without_declaration_is_the_constant():
    program = parse_ppy("x: nat; if (x < pi) { x = 1; }")
    assert program.instructions[0].cond.rhs == PI


@pytest.mark.parametrize("declaration", ["pi: nat;", "param pi: nat;", "param pi: real;", "const pi = 3;"])
def test_a_declared_pi_is_the_name(declaration):
    program = parse_ppy(f"{declaration} x: nat; if (x < pi) {{ x = 1; }}")
    cond = program.instructions[-1].cond
    assert cond.rhs == VarExpr("pi")


def test_a_program_variable_pi_keeps_its_meaning():
    """The test of §7.1 row 7: a program that declares a variable `pi` analyses as before, on both engines."""
    source = "pi: nat;\n{ pi = 3; } [1/2] { pi = 1; }\nquery Ex[pi];\n"
    for engine in ("sympy", "ginac"):
        config = ForwardAnalysisConfig(engine=ForwardAnalysisConfig.Engine[engine.upper()])
        result = AnalysisSession(parse_program(source), source=source, config=config,
                                 capture_output=True).run().to_json()
        assert result["error"] is None, result["error"]
        assert result["queries"][0]["value"] == "2"


def test_function_parameter_pi_is_the_name_in_its_body_only():
    program = parse_ppy("""
x: nat;
def f(pi: nat) -> nat { y: nat = pi; return y + pi; }
def g(a: nat) -> nat { return min(a, 2); }
x = f(1);
if (x < pi) { x = g(x); }
""")
    f, g = program.functions["f"], program.functions["g"]
    assert f.instructions[0].rhs == VarExpr("pi")
    assert f.returns.rhs == VarExpr("pi")
    assert isinstance(g.returns, MathCallExpr)
    assert program.instructions[-1].cond.rhs == PI


def test_functions_do_not_see_the_program_variables():
    """A function sees its own declarations and the program's constants and parameters, not its variables."""
    program = parse_ppy("pi: nat; param q: real; def f(a: nat) -> nat { a = 1; return a; } "
                        "def h(a: nat) -> nat { {a = 1;} [q / pi] {a = 0;} return a; } pi = f(1);")
    choice = program.functions["h"].instructions[0]
    assert choice.prob.rhs == PI


def test_block_declaration_of_pi_holds_to_the_end_of_its_block():
    program = parse_ppy("x: nat; if (x < pi) { x = 1; pi: nat = 2; x = pi; } x = 0; if (x < pi) { skip; }")
    if_instr = next(instr for instr in program.instructions if hasattr(instr, "cond"))
    assert if_instr.cond.rhs == PI
    assignments = [instr for instr in if_instr.true if getattr(instr, "lhs", None) == "x"]
    assert assignments[-1].rhs == VarExpr("pi")
    last = [instr for instr in program.instructions if hasattr(instr, "cond")][-1]
    assert last.cond.rhs == PI


def test_a_declared_function_wins_over_the_mathematical_one():
    program = parse_ppy("x: nat; def exp(a: nat) -> nat { return a + 1; } x = exp(2);")
    assert not isinstance(program.instructions[0].rhs, MathCallExpr)


def test_constant_values_and_query_expressions_are_resolved():
    program = parse_ppy("x: nat; const c: real = pi / 2; x = 1; query Ex[sqrt(x) + c];")
    assert program.constants["c"].lhs == PI
    assert isinstance(program.instructions[-1].expr.lhs, MathCallExpr)


def test_an_expression_without_its_program_keeps_pi_a_name():
    """`parse_ppy_expr` does not know the declarations: `pi` stays a name, calls are resolved."""
    assert parse_ppy_expr("pi + exp(x)") == BinopExpr(
        parse_ppy_expr("pi + 1").operator, VarExpr("pi"), MathCallExpr(MathFunction.EXP, [VarExpr("x")]))


def test_infer_of_a_function_named_like_a_mathematical_function():
    program = parse_ppy("d: dist; def exp(a: nat) -> nat { return a; } d = infer(exp, 2);")
    assert program.instructions[0].rhs.function.function == "exp"


@pytest.mark.parametrize("source, typ", [
    ("exp(1)", RealType()),
    ("pi", RealType()),
    ("min(x, 3)", NatType(None)),
    ("max(x, p)", RealType()),
    ("sin(x) + 1", RealType()),
])
def test_types(source, typ):
    program = parse_program("x: nat; param p: real; x = 1;")
    expr = parse_ppy("x: nat; param p: real; y: real; y = " + source + ";").instructions[-1].rhs
    assert get_type(program, expr) == typ


def test_arguments_are_numbers_as_for_arithmetic():
    """A Boolean counts as 0 or 1 (as in `true + true`); a `dist` is no number."""
    program = parse_program("x: nat; b: bool; d: dist; x = 1;")
    boolean = parse_ppy("x: nat; b: bool; y: real; y = exp(true and b);").instructions[-1].rhs
    assert get_type(program, boolean) == RealType()
    dist = parse_ppy("x: nat; d: dist; y: nat; y = min(d, 1);").instructions[-1].rhs
    assert isinstance(get_type(program, dist), CheckFail)


def test_a_real_function_value_is_not_assigned_to_nat():
    assert isinstance(check_program(parse_program("x: nat; x = exp(1);")), CheckFail)
    assert check_program(parse_program("x: nat; x = min(x, 2);")) is None


@pytest.mark.parametrize("source", ["exp(-p)", "log(1 + x) * pi", "min(x, 2, max(y, 1))", "sqrt(x / 3) ** 2",
                                    "-cos(pi / 3)", "tan(x) < pi"])
def test_ppy_printing_round_trip(source):
    program = parse_ppy(f"x, y: nat; param p: real; b: bool; b = {source} < 2;") if "<" not in source else \
        parse_ppy(f"x, y: nat; param p: real; b: bool; b = {source};")
    reparsed = parse_ppy(program_to_ppy(program))
    assert reparsed == program


def test_printing_writes_the_spellings():
    assert expr_to_ppy(MathCallExpr(MathFunction.MAX, [VarExpr("x"), PI])) == "max(x, pi)"


@pytest.mark.parametrize("source, value", [
    ("exp(x)", sympy.exp(sympy.Symbol("x"))),
    ("log(2) * pi", sympy.log(2) * sympy.pi),
    ("cos(pi / 3)", sympy.Rational(1, 2)),
    ("min(x, 2)", sympy.Min(sympy.Symbol("x"), 2)),
    ("max(1, 2, 3)", sympy.Integer(3)),
    ("sqrt(4)", sympy.Integer(2)),
])
def test_engine_text_reads_back_in_both_modes(source, value):
    """π is written `acos(-1)` (a call, like Euler's number `exp(1)`), so it is never read as a variable."""
    expr = parse_ppy(f"x: nat; y: real; y = {source};").instructions[-1].rhs
    text = to_engine_text(expr)
    for read in (parse_engine_text(text, ["x"]), parse_engine_text(text), _parse_to_sympy(expr)):
        assert _plain(read) == value


def _plain(expr):
    """``expr`` with symbols without assumptions (the engines give theirs real ones)."""
    return expr.subs({symbol: sympy.Symbol(symbol.name) for symbol in expr.free_symbols})


def test_engine_text_of_pi_on_ginac():
    prodigy_ginac = pytest.importorskip("prodigy_ginac")
    assert str(prodigy_ginac.Dist(to_engine_text(PI), [])) == "Pi"


@pytest.mark.parametrize("source, construct", [
    ("x: nat; {x = 1;} [exp(-1)] {x = 0;} query Ex[x];", "function exp"),
    ("x: nat; x = 2; if (x < pi) { x = 1; } query Ex[x];", "constant pi"),
    ("x: nat; x = min(x, 3); query Ex[x];", "function min"),
    ("x: nat; x = 4; query Ex[sqrt(x)];", "function sqrt"),
    ("x: nat; def f(a: nat) -> nat { return max(a, 2); } x = f(1); query Ex[x];", "function max"),
    ("x: nat; x = 1; if (log(x + 1) < 1) { x = 0; } query Ex[x];", "function log"),
    ("x: nat; x = 1; observe(sin(x) > 0); query Ex[x];", "function sin"),
    ("x: nat; x = 1; query Pr[cos(x) < 1];", "function cos"),
    ("x: nat; x = 1; while (tan(x) < 0) { x = 0; } query Ex[x];", "function tan"),
])
def test_analysis_answers_not_implemented_naming_the_construct(source, construct):
    for engine in ("SYMPY", "GINAC"):
        config = ForwardAnalysisConfig(engine=ForwardAnalysisConfig.Engine[engine])
        result = AnalysisSession(parse_program(source), source=source, config=config,
                                 capture_output=True).run().to_json()
        assert result["error"]["type"] == "NotImplementedError"
        assert f"The {construct} " in result["error"]["message"]
        assert "not implemented" in result["error"]["message"]


def test_first_builtin():
    assert first_builtin(parse_ppy_expr("x + 1")) is None
    assert first_builtin(parse_ppy_expr("x + exp(log(2))")).function == MathFunction.EXP


def test_simulator_computes_min_and_max_exactly_and_declines_the_rest():
    simulation = simulate(parse_program("x: nat; x = max(min(5, 3), 2);"), 3, seed=1)
    assert [sample["x"] for sample in simulation.samples] == [3, 3, 3]
    with pytest.raises(UnsupportedConstruct):
        simulate(parse_program("x: nat; {x = 1;} [exp(-1)] {x = 0;}"), 3, seed=1)
