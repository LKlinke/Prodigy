"""The named fragments of :mod:`prodigy.language.fragments`: the first construct outside, its position, and the order
of the search; generic properties over the example library."""
import pytest

from prodigy.language import IfInstr, ObserveInstr, WhileInstr, parse_program
from prodigy.language.ast.walk import Walk, walk_instrs
from prodigy.language.fragments import (LOOP_FREE_BODY, TEMPLATE_CALCULUS, WITHOUT_OBSERVE, UnsupportedProgram, check,
                                        check_expression, outside, outside_expression)
from prodigy.language.ppy_parser import parse_ppy_expr
from tests.examples.catalog import CATALOG


def _program(body):
    return parse_program(f"x: nat;\ny: nat;\n{body}\n", "ppy")


def test_the_first_construct_outside_and_its_position():
    program = _program("x = 1;\nif (x > 0) {\n  { x = 2; } [1/2] { y = x ** 2; }\n}\ny = poisson(1);")
    found = outside(TEMPLATE_CALCULUS, program.instructions)
    assert found is not None
    assert found.reason == "unsupported binary operator in x ** 2"
    assert str(found.node) == "x ** 2"
    assert (found.span.line, found.span.column) == (5, 22)   # the innermost instruction, `y = x ** 2`
    with pytest.raises(UnsupportedProgram, match=r"x \*\* 2"):
        check(TEMPLATE_CALCULUS, program.instructions)


@pytest.mark.parametrize("body, reason", [
    # an instruction before its expressions, its expressions before its nested instructions
    ("if (x ** 2 > 0) { while (x > 0) { x = x - 1; } }", "unsupported binary operator in x ** 2"),
    ("if (x > 0) { while (x ** 2 > 0) { x = x - 1; } }", "nested loops are not supported by the exact template "
                                                         "calculus"),
    # the branches in program order
    ("{ x = poisson(1); } [1/2] { x = x ** 2; }", "unsupported distribution poisson(1)"),
    ("if (x > 0) { skip; } else { x = x ** 2; }", "unsupported binary operator in x ** 2"),
])
def test_the_order_of_the_search(body, reason):
    found = outside(TEMPLATE_CALCULUS, _program(body).instructions)
    assert found is not None and found.reason == reason


def test_a_loop_free_body_accepts_calls_but_not_loops():
    program = _program("x = poisson(2) + binomial(y, 1/2);\nwhile (x > 0) { x = x - 1; }")
    assert outside(TEMPLATE_CALCULUS, program.instructions[:1]).reason.startswith("unsupported expression")
    assert outside(LOOP_FREE_BODY, program.instructions[:1]) is None
    found = outside(LOOP_FREE_BODY, program.instructions)
    assert isinstance(found.node, WhileInstr) and found.span.line == 4


def test_without_observe_names_the_innermost_observe():
    program = _program("while (x > 0) {\n  if (y == 0) { observe(x > 1); } else { x = x - 1; }\n}")
    found = outside(WITHOUT_OBSERVE, program.instructions)
    assert isinstance(found.node, ObserveInstr) and found.instruction is found.node
    assert found.span.line == 4
    assert outside(WITHOUT_OBSERVE, _program("while (x > 0) { x = poisson(x); }").instructions) is None


def test_expressions_on_their_own():
    assert outside_expression(TEMPLATE_CALCULUS, parse_ppy_expr("x + 1 < 3 and not (y == 0)")) is None
    found = outside_expression(TEMPLATE_CALCULUS, parse_ppy_expr("x ** 2 < 3"))
    assert found.reason.startswith("unsupported binary operator") and found.span is None
    with pytest.raises(UnsupportedProgram, match="unsupported expression"):
        check_expression(TEMPLATE_CALCULUS, parse_ppy_expr("poisson(1)"))
    assert outside_expression(LOOP_FREE_BODY, parse_ppy_expr("poisson(1) + 1")) is None


def _parts(program):
    """The whole program, its function bodies, and every nested instruction sequence."""
    yield program.instructions
    for function in program.functions.values():
        yield function.instructions
    for ref in walk_instrs(Walk.DOWN, program.instructions):
        if isinstance(ref.val, WhileInstr):
            yield ref.val.body
        elif isinstance(ref.val, IfInstr):
            yield ref.val.true
            yield ref.val.false


@pytest.mark.parametrize("example", CATALOG.programs, ids=lambda p: p.id)
def test_on_the_example_library(example):
    """``WITHOUT_OBSERVE`` sees every ``observe`` that :func:`walk_instrs` sees, and the template calculus is a
    sub-fragment of the loop-free bodies."""
    program = parse_program(example.source(), "ppy")
    for part in _parts(program):
        has_observe = any(isinstance(ref.val, ObserveInstr) for ref in walk_instrs(Walk.DOWN, part))
        assert (outside(WITHOUT_OBSERVE, part) is not None) == has_observe
        if outside(TEMPLATE_CALCULUS, part) is None:
            assert outside(LOOP_FREE_BODY, part) is None
