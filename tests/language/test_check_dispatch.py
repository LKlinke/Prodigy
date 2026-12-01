"""The type checker has one handler per node class (#513, review L2): a new construct of the AST fails here until
its rule exists in `prodigy/language/check/expressions.py` or `instructions.py`."""
from typing import get_args

import pytest

from prodigy.language.ast import Expr, ExprClass, Instr, InstrClass, Program, SubstExpr, VarExpr
from prodigy.language.check import get_type
from prodigy.language.check.context import check_node, type_of
from tests.language.node_classes import NOT_IN_PROGRAMS, node_classes


def test_the_unions_list_every_node_class() -> None:
    assert set(get_args(Expr)) == node_classes(ExprClass)
    assert set(get_args(Instr)) == node_classes(InstrClass)


@pytest.mark.parametrize("cls", sorted(node_classes(ExprClass) - NOT_IN_PROGRAMS, key=lambda cls: cls.__name__))
def test_every_expression_has_a_type_rule(cls: type) -> None:
    assert cls in type_of.registry, f"no type rule for {cls.__name__}"


@pytest.mark.parametrize("cls", sorted(node_classes(InstrClass), key=lambda cls: cls.__name__))
def test_every_instruction_has_a_check(cls: type) -> None:
    assert cls in check_node.registry, f"no check for {cls.__name__}"


def test_a_node_without_a_rule_is_a_bug_of_the_checker() -> None:
    program = Program(list(), dict(), dict(), dict(), dict(), list())
    with pytest.raises(Exception, match="no rule for SubstExpr"):
        get_type(program, SubstExpr({}, VarExpr("x")))
