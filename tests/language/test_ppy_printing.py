"""`str()` of every node, operator and type is `.ppy` (#513): the printer and the engine text have one handler per
node class, and a function prints with the signature it was written with."""
from typing import Set

import pytest

from prodigy.language import parse_program
from prodigy.language.ast import (Binop, BinopExpr, BoolType, DistributionType, ExprClass, Function, InstrClass,
                                  NatType, RealType, SubstExpr, Unop, UnopExpr, VarExpr)
from prodigy.language.check import check_program
from prodigy.language.check.compatibility import type_name
from prodigy.language.diagnostics import check_failure_diagnostic
from prodigy.language.engine_text import to_engine_text
from prodigy.language.ppy_parser import parse_ppy
from prodigy.language.ppy_printer import _expr, _statement, program_to_ppy

NOT_IN_PROGRAMS = {SubstExpr}
"""Built by program transformations, never by the parser: no `.ppy` syntax (printed as their `repr`)."""


def _subclasses(base: type) -> Set[type]:
    found = set()
    for cls in base.__subclasses__():
        found |= _subclasses(cls)
        if cls.__module__.startswith("prodigy.language.ast."):
            found.add(cls)
    return found


@pytest.mark.parametrize("cls", sorted(_subclasses(ExprClass) - NOT_IN_PROGRAMS, key=lambda cls: cls.__name__))
def test_every_expression_prints(cls: type) -> None:
    assert cls in _expr.registry, f"the printer has no handler for {cls.__name__}"


@pytest.mark.parametrize("cls", sorted(_subclasses(ExprClass), key=lambda cls: cls.__name__))
def test_every_expression_has_engine_text(cls: type) -> None:
    assert cls in to_engine_text.registry, f"engine_text has no handler for {cls.__name__}"


@pytest.mark.parametrize("cls", sorted(_subclasses(InstrClass), key=lambda cls: cls.__name__))
def test_every_instruction_prints(cls: type) -> None:
    assert cls in _statement.registry, f"the printer has no handler for {cls.__name__}"


def test_engine_text_rejects_what_is_no_expression() -> None:
    with pytest.raises(TypeError, match="int is not an expression"):
        to_engine_text(3)  # type: ignore[arg-type]


@pytest.mark.parametrize("node, text", [
    (Binop.EQ, "=="), (Binop.AND, "and"), (Binop.OR, "or"), (Binop.POWER, "**"), (Binop.LEQ, "<="),
    (Unop.NEG, "not"), (Unop.MINUS, "-"),
    (NatType(None), "nat"), (BoolType(), "bool"), (RealType(), "real"), (DistributionType(), "dist"),
])
def test_operators_and_types_print_as_ppy(node: object, text: str) -> None:
    assert str(node) == text
    assert f"{node}" == text


def test_type_name_is_the_ppy_type() -> None:
    program = parse_program("x: nat[0, 3];")
    assert type_name(program.variables["x"]) == "nat[0, 3]"
    assert type_name(DistributionType()) == "dist"


def test_unary_minus_prints_as_ppy() -> None:
    assert str(UnopExpr(Unop.MINUS, VarExpr("x"))) == "-x"
    assert str(UnopExpr(Unop.NEG, VarExpr("b"))) == "not b"


def test_a_binary_expression_prints_as_ppy() -> None:
    assert str(BinopExpr(Binop.EQ, VarExpr("x"), VarExpr("y"))) == "x == y"


SOURCES = [
    "def f(a: nat) -> nat {\n    y: nat = a + 1;\n    return y;\n}\nx: nat;\nx = f(2);\n",
    "def g(a: nat, b: nat) -> nat {\n    y: nat;\n    if (a < b) {\n        y = a;\n    } else {\n"
    "        y = b;\n    }\n    return y;\n}\nx: nat;\nx = g(1, 2);\n",
    "def h() -> nat {\n    return 3;\n}\nx: nat;\nx = h();\n",
]


@pytest.mark.parametrize("source", SOURCES)
def test_a_function_keeps_its_arity(source: str) -> None:
    program = parse_ppy(source)
    printed = program_to_ppy(program)
    again = parse_ppy(printed)
    assert again == program
    for name, function in program.functions.items():
        assert again.functions[name].parameter_count == function.parameter_count
    assert program_to_ppy(again) == printed


def test_locals_are_declared_in_the_body() -> None:
    program = parse_ppy("def f(a: nat) -> nat {\n    y: nat = a + 1;\n    return y;\n}\nx: nat;\nx = f(2);\n")
    printed = program_to_ppy(program)
    assert "def f(a: nat) -> nat {" in printed
    assert "y: nat" in printed


def test_str_of_a_function_is_its_body() -> None:
    program = parse_ppy("def f(a: nat) -> nat {\n    y: nat = a + 1;\n    return y;\n}\nx: nat;\nx = f(2);\n")
    text = str(program.functions["f"])
    assert text.splitlines()[-1] == "return y;"
    assert "def " not in text


def test_a_function_without_a_parameter_count_takes_all_declarations() -> None:
    function = parse_ppy("def f(a: nat) -> nat {\n    return a;\n}\nx: nat;\nx = f(2);\n").functions["f"]
    built = Function.from_parse(function.declarations, function.instructions, function.returns)
    assert built.parameter_count is None
    assert built.parameter_count_or_all() == len(function.declarations)
    assert built == function


def test_a_type_mismatch_names_the_ppy_types() -> None:
    source = "d: dist; x: nat; x = d;"
    failure = check_program(parse_program(source))
    assert failure is not None
    message = check_failure_diagnostic(source, failure)["message"]
    assert "DistributionType" not in message
    assert "dist" in message
