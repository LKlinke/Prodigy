"""The fragment of the exact template calculus on the typed AST (T14 of #512): `check(TEMPLATE_CALCULUS, ...)` names the first
construct outside it, and the affine forms of `linear_form(..., monus_safe=True)` accept a slightly larger, sound
fragment than the tuple IR did; the calculus agrees with the forward analysis there, on both engines."""
import random
from fractions import Fraction

import pytest
import sympy

from prodigy.analysis.context import ProgramState
from prodigy.analysis.session import compute_semantics
from prodigy.analysis.config import ForwardAnalysisConfig
from prodigy.analysis.instructionhandler.program_info import ProgramInfo
from prodigy.analysis.loops.invariants.bounds import explicit
from prodigy.analysis.loops.invariants.bounds.egcalc import Denominator, GFCalculus
from prodigy.analysis.loops.invariants.bounds.fragment import eval_number
from prodigy.language import parse_program
from prodigy.language.fragments import (LOOP_FREE_BODY, TEMPLATE_CALCULUS, WITHOUT_OBSERVE, UnsupportedProgram, check,
                                        outside)
from prodigy.language.ppy_parser import parse_ppy_expr
from tests.distribution.engines import ENGINES, skip_unless_installed

Engine = ForwardAnalysisConfig.Engine
VARIABLES = ["x", "y"]


def _program(body):
    return parse_program(f"x: nat;\ny: nat;\n{body}\n", "ppy")


@pytest.mark.parametrize("body, construct", [
    ("while (x > 0) { x = x - 1; }", "nested loops"),
    ("x = x ** 2;", "unsupported binary operator"),
    ("x = poisson(2);", "unsupported distribution"),
    ("x = geometric(1/2) + 1;", "unsupported expression"),
    ("x = unif(0, y ** 2);", "unsupported binary operator"),
])
def test_check_names_the_construct(body, construct):
    with pytest.raises(UnsupportedProgram, match=construct):
        check(TEMPLATE_CALCULUS, _program(body).instructions)


@pytest.mark.parametrize("body", ["x = unif(0, y);", "{ x = 1; } [y/2] { x = 2; }"])
def test_constants_are_required_where_mass_arrives(body):
    """A non-constant probability or argument is in the fragment; the calculus rejects it only on mass (a loop body
    that no mass reaches may use parameters, as on `main`)."""
    instructions = _program(body).instructions
    check(TEMPLATE_CALCULUS, instructions)
    calc = GFCalculus(VARIABLES, Denominator([Fraction(0), Fraction(0)], [1, 1]))
    assert not calc.run(instructions, {})
    with pytest.raises(UnsupportedProgram, match="not a constant"):
        calc.run(instructions, {(0, 1): Fraction(1)})


def test_a_loop_free_body_accepts_any_call():
    instructions = _program("x = poisson(2) + 1;\n{ x = 1; } [y/4] { observe(x == 0); }").instructions
    check(LOOP_FREE_BODY, instructions)
    assert outside(WITHOUT_OBSERVE, instructions) is not None
    with pytest.raises(UnsupportedProgram, match="nested loops"):
        check(LOOP_FREE_BODY, _program("if (x > 0) { while (x > 0) { x = x - 1; } }").instructions)


def test_probabilities_are_rational():
    assert eval_number(parse_ppy_expr("1 - 1/3")) == Fraction(2, 3)   # rational, not monus


# Accepted now; all but `(x + y) - y + 1` were rejected by the tuple IR: a constant `%`, cancelling variables in
# a guard or an assignment, division in a sum.
LARGER = [
    "x = x + 7 % 3;",
    "x = y - y;",
    "x = x + (2*y)/2;",
    "x = (x + y) - y + 1;",
    "if (x + y - y < 3) { x = x + 1; } else { y = y + 1; }",
    "observe(x + 4 % 3 >= 2);",
]


@pytest.mark.parametrize("engine", ENGINES)
@pytest.mark.parametrize("body", LARGER)
def test_calculus_agrees_with_forward_analysis_on_the_larger_fragment(engine, body):
    skip_unless_installed(engine)
    program = _program(body)
    check(TEMPLATE_CALCULUS, program.instructions)
    config = ForwardAnalysisConfig(engine=engine)
    syms = {v: sympy.Symbol(v) for v in VARIABLES}
    rng = random.Random(512)
    # y needs a finite-support template where it is added to x
    calc = GFCalculus(VARIABLES, Denominator([Fraction(1, 2), Fraction(0)], [1, 1]))
    poly = {(rng.randint(0, 4), rng.randint(0, 4)): Fraction(rng.randint(1, 5), 7) for _ in range(4)}
    ours = calc.run(program.instructions, poly)
    dist = config.factory.from_expr(calc.to_expr(poly), *VARIABLES)
    zero = config.factory.from_expr("0", *VARIABLES)
    out, _ = compute_semantics(program.instructions, ProgramInfo(program), ProgramState(dist, zero), config=config)
    diff = sympy.sympify(str(out).replace("^", "**"), locals=syms) - \
        sympy.sympify(calc.to_expr(ours).replace("^", "**"), locals=syms)
    point = {s: sympy.Rational(rng.randint(1, 9), 23) for s in syms.values()}
    assert abs(complex(diff.subs(point).evalf(30))) < 1e-20


@pytest.mark.parametrize("body", LARGER)
def test_explicit_semantics_agrees_on_the_larger_fragment(body):
    program = _program(body)
    calc = GFCalculus(VARIABLES, Denominator([Fraction(0), Fraction(0)], [1, 1]))
    poly = {(x, y): Fraction(1, 12) for x in range(4) for y in range(3)}
    expected = explicit.apply(program.instructions, poly, VARIABLES)
    assert {k: v for k, v in calc.run(program.instructions, poly).items() if v != 0} == expected
