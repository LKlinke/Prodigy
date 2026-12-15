"""
The engine text of expressions (P5a, T6). :func:`~prodigy.language.engine_text.to_engine_text` writes the text the
engines read before ``str()`` of the AST became ``.ppy`` (:func:`_legacy_text`, a frozen copy of the old
``__str__`` methods), except that a fraction or negative literal as an operand is now in parentheses: the old text
``1/2 / 3/4`` meant ``((1/2)/3)/4``. The engines read engine text as the expression it writes
(:func:`_sympy_of` builds the expression from the tree directly).
"""
from decimal import Decimal
from fractions import Fraction

import pytest
import sympy
from hypothesis import given, settings
from hypothesis import strategies as st

from prodigy.language import (Binop, BinopExpr, BoolLitExpr, CategoricalExpr, ExpectationExpr, FunctionCallExpr,
                              InferExpr, NatLitExpr, ProbabilityExpr, RealLitExpr, SampleExpr, SubstExpr, Unop,
                              UnopExpr, VarExpr)
from prodigy.distribution.engine_text import parse_engine_text
from prodigy.distribution.result import NotRepresentable
from prodigy.language.engine_text import to_engine_text

pytestmark = pytest.mark.fuzz

_OPERATORS = {Binop.OR: "||", Binop.AND: "&", Binop.LEQ: "<=", Binop.LT: "<", Binop.GT: ">", Binop.GEQ: ">=",
              Binop.EQ: "=", Binop.PLUS: "+", Binop.MINUS: "-", Binop.TIMES: "*", Binop.POWER: "^",
              Binop.DIVIDE: "/", Binop.MODULO: "%", Binop.FLOOR_DIVIDE: "//"}


_CHAINS = ({Binop.PLUS, Binop.MINUS}, {Binop.TIMES, Binop.DIVIDE})


# pylint: disable=too-many-return-statements
def _legacy_text(expr) -> str:
    """``str()`` of an expression before P5a PR 2 (the ``__str__`` methods of ``ast/expressions.py``), with one change of
    #572 PR 7b: the left operand of a chain of ``+ -`` or ``* /`` has no parentheses (``x + y - z``), so that a long
    sum is no deep nesting."""
    def parens(inner) -> str:
        simple = (VarExpr, BoolLitExpr, NatLitExpr, RealLitExpr, UnopExpr, ProbabilityExpr, ExpectationExpr)
        return _legacy_text(inner) if isinstance(inner, simple) else f"({_legacy_text(inner)})"

    if isinstance(expr, VarExpr):
        return expr.var
    if isinstance(expr, BoolLitExpr):
        return str(expr.value).lower()
    if isinstance(expr, (NatLitExpr, RealLitExpr)):
        return str(expr.value)
    if isinstance(expr, UnopExpr):
        return f"not {parens(expr.expr)}" if expr.operator == Unop.NEG else f"-{parens(expr.expr)}"
    if isinstance(expr, BinopExpr):
        if expr.operator == Binop.POWER:
            return f"({_legacy_text(expr.lhs)}) ^ ({_legacy_text(expr.rhs)})"
        chain = next((ops for ops in _CHAINS if expr.operator in ops), ())
        left = _legacy_text(expr.lhs) if isinstance(expr.lhs, BinopExpr) and expr.lhs.operator in chain \
            else parens(expr.lhs)
        return f"{left} {_OPERATORS[expr.operator]} {parens(expr.rhs)}"
    if isinstance(expr, CategoricalExpr):
        return " + ".join(f"{parens(e)} : {parens(p)}" for e, p in expr.exprs)
    if isinstance(expr, SubstExpr):
        substs = ", ".join(f"{key}/{_legacy_text(value)}" for key, value in expr.subst.items())
        return f"({_legacy_text(expr.expr)})[{substs}]"
    if isinstance(expr, FunctionCallExpr):
        params = ", ".join([_legacy_text(p) for p in expr.params[0]]
                           + [f"{var} := {_legacy_text(e)}" for var, e in expr.params[1].items()])
        return f"{expr.function}({params})"
    if isinstance(expr, InferExpr):
        return f"infer {{ {_legacy_text(expr.function)} }}"
    if isinstance(expr, SampleExpr):
        return f"sample {{ {expr.dist} }}"
    if isinstance(expr, ProbabilityExpr):
        return f"Pr[{_legacy_text(expr.cond)}]"
    assert isinstance(expr, ExpectationExpr)
    return f"Ex[{_legacy_text(expr.expr)}]"


_NAMES = st.sampled_from(["x", "y", "n", "p", "E", "S", "pi"])
_NATS = st.integers(min_value=0, max_value=50).map(NatLitExpr)
_DECIMALS = st.decimals(min_value=Decimal("0"), max_value=Decimal("9.99"), places=2).map(lambda d: RealLitExpr(str(d)))
_REALS = st.one_of(
    st.fractions(min_value=Fraction(-5), max_value=Fraction(5), max_denominator=12).map(RealLitExpr), _DECIMALS)
_ARITHMETIC_OPS = st.sampled_from([Binop.PLUS, Binop.MINUS, Binop.TIMES, Binop.DIVIDE])
_EXPONENTS = st.one_of(_NAMES.map(VarExpr), st.integers(min_value=0, max_value=4).map(NatLitExpr),
                       st.fractions(min_value=Fraction(-3), max_value=Fraction(3), max_denominator=4).map(RealLitExpr))
"""Exponents of powers: small literals (also fractions and negative ones, which the text puts in parentheses) and
names. A computed exponent can be a huge natural (``13^50``): SymPy then evaluates a power such as
``5.42^(13^50)`` in integer arithmetic that runs for hours and that no time limit interrupts (#523)."""
_ALL_OPS = st.sampled_from(list(_OPERATORS))


def _arithmetic():
    leaves = st.one_of(_NAMES.map(VarExpr), _NATS, _REALS)
    return st.recursive(leaves, lambda inner: st.one_of(
        st.builds(BinopExpr, _ARITHMETIC_OPS, inner, inner),
        st.builds(BinopExpr, st.just(Binop.POWER), inner, st.one_of(_EXPONENTS, _EXPONENTS.map(
            lambda e: UnopExpr(Unop.MINUS, e)))),
        st.builds(lambda e: UnopExpr(Unop.MINUS, e), inner),
        st.builds(lambda name, args: FunctionCallExpr(name, (args, {})), st.sampled_from(["exp", "log", "sqrt"]),
                  st.lists(inner, min_size=1, max_size=1))), max_leaves=8)


def _any_expr():
    """Expressions of every kind whose literals are naturals and unsigned decimals (the text is unchanged)."""
    leaves = st.one_of(_NAMES.map(VarExpr), _NATS, _DECIMALS, st.booleans().map(BoolLitExpr))
    return st.recursive(leaves, lambda inner: st.one_of(
        st.builds(BinopExpr, _ALL_OPS, inner, inner),
        st.builds(UnopExpr, st.sampled_from([Unop.NEG, Unop.MINUS]), inner),
        st.builds(lambda name, args, named: FunctionCallExpr(name, (args, named)), st.sampled_from(["f", "unif"]),
                  st.lists(inner, max_size=2), st.dictionaries(st.sampled_from(["a", "b"]), inner, max_size=1)),
        st.builds(lambda e, name, value: SubstExpr({name: value}, e), inner, _NAMES, inner),
        st.builds(lambda e: ProbabilityExpr(BinopExpr(Binop.EQ, VarExpr("d"), e)), _NATS),
        st.just(ExpectationExpr(VarExpr("d"))),
        st.just(SampleExpr("d")),
        st.builds(lambda args: InferExpr(FunctionCallExpr("f", (args, {}))), st.lists(inner, max_size=2)),
        st.builds(lambda a, b: CategoricalExpr([(a, RealLitExpr("0.25")), (b, RealLitExpr("0.75"))]), inner, inner),
    ), max_leaves=10)


@settings(max_examples=400, deadline=None)
@given(_any_expr())
def test_engine_text_is_the_text_the_engines_read(expr):
    assert to_engine_text(expr) == _legacy_text(expr)


def _sympy_of(expr) -> sympy.Expr:
    """The arithmetic expression ``expr`` as SymPy builds it from the tree, without any text."""
    if isinstance(expr, VarExpr):
        return sympy.Symbol(expr.var, real=True)
    if isinstance(expr, (NatLitExpr, RealLitExpr)):
        return sympy.Rational(str(expr.value))
    if isinstance(expr, UnopExpr):
        return -_sympy_of(expr.expr)
    if isinstance(expr, FunctionCallExpr):
        return getattr(sympy, expr.function)(*map(_sympy_of, expr.params[0]))
    operations = {Binop.PLUS: lambda a, b: a + b, Binop.MINUS: lambda a, b: a - b, Binop.TIMES: lambda a, b: a * b,
                  Binop.DIVIDE: lambda a, b: a / b, Binop.POWER: lambda a, b: a ** b}
    return operations[expr.operator](_sympy_of(expr.lhs), _sympy_of(expr.rhs))


@settings(max_examples=300, deadline=None)
@given(_arithmetic())
def test_engines_read_engine_text_as_the_expression(expr):
    """The engine text of an arithmetic expression, with fraction and negative literals as operands, parses to the
    expression itself (``parse(to_engine_text(e)) == e``)."""
    try:
        expected = _sympy_of(expr)
    except (ZeroDivisionError, OverflowError, ValueError):
        return
    parsed = parse_engine_text(to_engine_text(expr), rational=True,
                               symbol=lambda name: sympy.Symbol(name, real=True))
    assert parsed == expected or sympy.simplify(parsed - expected) == 0


def test_the_text_of_a_value_the_language_cannot_write_is_never_parsed():
    # the message of a NotRepresentable result is no value; SymPy's parser would read its words as symbols
    with pytest.raises(ValueError, match="complex number"):
        parse_engine_text(str(NotRepresentable("complex number")))


@pytest.mark.parametrize("operator", [Binop.PLUS, Binop.TIMES])
def test_a_long_chain_is_written_and_read_without_recursion(operator):
    # a result can be a sum of thousands of terms; neither the writer nor the parser may nest per term
    expr = BinopExpr.reduce(operator, [BinopExpr(Binop.POWER, VarExpr("x"), NatLitExpr(k)) for k in range(3000)])
    text = to_engine_text(expr)
    depth = deepest = 0
    for char in text:
        depth += {"(": 1, ")": -1}.get(char, 0)
        deepest = max(deepest, depth)
    assert deepest <= 2
    parsed = parse_engine_text(text, ["x"])
    x = sympy.Symbol("x")
    expected = sympy.Add(*[x ** k for k in range(3000)]) if operator == Binop.PLUS else x ** (2999 * 3000 // 2)
    assert parsed == expected
