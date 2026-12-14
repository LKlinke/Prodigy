"""
------------------------
Pretty printer for .ppy
------------------------

Prints an AST in the ``.ppy`` syntax, with the canonical spelling ``and``,
``or`` and ``not``. Parsing the output with :func:`prodigy.language.ppy_parser.parse_ppy`
gives back an equal AST. Comments are not part of the AST.

.. doctest::

    >>> from prodigy.language.parser import parse_program
    >>> program = parse_program("x: nat; param p: real; {x = x + 1;} [p] {x = 0;} query Pr[x == 1];")
    >>> print(program_to_ppy(program), end="")
    x: nat;
    param p: real;
    {
        x = x + 1;
    } [p] {
        x = 0;
    }
    query Pr[x == 1];
"""
from __future__ import annotations

import functools
from decimal import Decimal
from fractions import Fraction
from typing import Dict, List, Set, Tuple, Union, cast, get_args

from prodigy.language.ast import (AbortInstr, AsgnInstr, Binop, BinopExpr, BoolLitExpr, BoolType, CategoricalExpr,
                                  ChoiceInstr, ConstantExpr, ConstDecl, CovarianceInstr, Decl, DistributionType,
                                  ExpectationExpr, ExpectationInstr, Expr, ExprClass, Function, FunctionCallExpr,
                                  FunctionDecl, IfInstr, InferExpr, Instr, LocalDeclInstr, LoopInstr, MathCallExpr,
                                  NatLitExpr, NatType, ObserveInstr, OptimizationQuery, OptimizationType,
                                  ParameterDecl, PlotInstr, PrintInstr, ProbabilityExpr, ProbabilityQueryInstr,
                                  Program, QueryInstr, RealLitExpr, RealType, SampleExpr, SkipInstr, Type, Unop,
                                  UnopExpr, VarDecl, VarExpr, VarianceInstr, Walk, WhileInstr, instr_exprs, names_in,
                                  walk_instrs)
from prodigy.language.ast.declarations import DeclClass
from prodigy.language.ast.instructions import InstrClass
from prodigy.language.ast.types import TypeClass
from prodigy.language.engine_text import to_engine_text
from prodigy.language.ppy_grammar import PPY_KEYWORDS

_INDENT = "    "


class PpyPrintError(ValueError):
    """The AST cannot be written in ``.ppy`` (e.g. a name that is a keyword there)."""


# Precedence levels, as in the grammar of prodigy.language.ppy_grammar
_OR, _AND, _NOT, _COMPARE, _SUM, _PRODUCT, _UNARY, _POWER, _ATOM = range(1, 10)

_BINOPS = {
    Binop.OR: ("or", _OR),
    Binop.AND: ("and", _AND),
    Binop.LEQ: ("<=", _COMPARE),
    Binop.LT: ("<", _COMPARE),
    Binop.GT: (">", _COMPARE),
    Binop.GEQ: (">=", _COMPARE),
    Binop.EQ: ("==", _COMPARE),
    Binop.PLUS: ("+", _SUM),
    Binop.MINUS: ("-", _SUM),
    Binop.TIMES: ("*", _PRODUCT),
    Binop.DIVIDE: ("/", _PRODUCT),
    Binop.FLOOR_DIVIDE: ("//", _PRODUCT),
    Binop.MODULO: ("%", _PRODUCT),
    Binop.POWER: ("**", _POWER),
}

_UNOPS = {Unop.NEG: ("not", _NOT), Unop.MINUS: ("-", _UNARY)}


def _name(name: str) -> str:
    if name in PPY_KEYWORDS:
        raise PpyPrintError(
            f"'{name}' is a reserved word in .ppy and cannot be used as a name; rename it first.")
    return name


def _is_negation(expr: BinopExpr) -> bool:
    # both parsers represent -e as (-1) * e
    lhs = expr.lhs
    return (expr.operator == Binop.TIMES and isinstance(lhs, RealLitExpr)
            and isinstance(lhs.value, Fraction) and lhs.value == -1)


def _wrap(expr: Expr, minimum: int) -> str:
    text, level = _expr(expr)
    return text if level >= minimum else f"({text})"


def _call_arguments(positional: List[Expr], named: Dict[str, Expr]) -> List[str]:
    return [expr_to_ppy(arg) for arg in positional] + \
        [f"{_name(var)} = {expr_to_ppy(arg)}" for var, arg in named.items()]


@functools.singledispatch
def _expr(expr: Expr) -> Tuple[str, int]:
    """Print an expression and return it with its precedence level (one handler per expression class)."""
    raise PpyPrintError(f"{type(expr).__name__} has no .ppy syntax.")


@_expr.register
def _variable(expr: VarExpr) -> Tuple[str, int]:
    return _name(expr.var), _ATOM


@_expr.register
def _bool_literal(expr: BoolLitExpr) -> Tuple[str, int]:
    return ("true" if expr.value else "false"), _ATOM


@_expr.register
def _nat_literal(expr: NatLitExpr) -> Tuple[str, int]:
    if expr.value < 0:
        raise PpyPrintError(f"The negative literal {expr.value} cannot be written in .ppy.")
    return str(expr.value), _ATOM


@_expr.register
def _real(expr: RealLitExpr) -> Tuple[str, int]:
    if expr.is_infinite():
        if expr.value < 0:
            raise PpyPrintError("Negative infinity cannot be written in .ppy.")
        return "∞", _ATOM
    value = expr.value
    if value < 0:
        raise PpyPrintError(f"The negative literal {value} cannot be written in .ppy.")
    if isinstance(value, Fraction):
        # a quotient of two nat literals is parsed back into this Fraction
        return f"{value.numerator}/{value.denominator}", _PRODUCT
    assert isinstance(value, Decimal)
    text = str(value)
    if not any(char in text for char in ".eE"):
        text += "."  # Decimal("5.") prints as "5", which would parse as nat
    return text, _ATOM


@_expr.register
def _unary(expr: UnopExpr) -> Tuple[str, int]:
    # Unop.MINUS is not produced by the parser (which writes -e as (-1) * e); it prints as -e all the same
    symbol, level = _UNOPS[expr.operator]
    separator = " " if expr.operator == Unop.NEG else ""
    operand = expr.expr
    if expr.operator == Unop.MINUS and isinstance(operand, RealLitExpr) and isinstance(operand.value, Fraction) \
            and operand.value > 0:
        # -(p/q) and (-p)/q are the same number: written -p/q
        return f"-{_expr(operand)[0]}", _PRODUCT
    return f"{symbol}{separator}{_wrap(operand, level)}", level


@_expr.register
def _binary(expr: BinopExpr) -> Tuple[str, int]:
    if _is_negation(expr):
        return f"-{_wrap(expr.rhs, _UNARY)}", _UNARY
    symbol, level = _BINOPS[expr.operator]
    if level == _POWER:
        # right associative; the exponent may be a unary minus
        return f"{_wrap(expr.lhs, _ATOM)} ** {_wrap(expr.rhs, _UNARY)}", level
    if level == _COMPARE:
        # comparisons do not chain
        return f"{_wrap(expr.lhs, _SUM)} {symbol} {_wrap(expr.rhs, _SUM)}", level
    # left associative: a chain of operators of one level (a long sum of a result) is walked in a loop, so that
    # its length is not bounded by the recursion limit
    parts = [f" {symbol} {_wrap(expr.rhs, level + 1)}"]
    left = expr.lhs
    while isinstance(left, BinopExpr) and not _is_negation(left) and _BINOPS[left.operator][1] == level:
        parts.append(f" {_BINOPS[left.operator][0]} {_wrap(left.rhs, level + 1)}")
        left = left.lhs
    return _wrap(left, level) + "".join(reversed(parts)), level


@_expr.register
def _categorical(expr: CategoricalExpr) -> Tuple[str, int]:
    pairs = ", ".join(f"{expr_to_ppy(value)}: {expr_to_ppy(prob)}" for value, prob in expr.exprs)
    return f"categorical({{{pairs}}})", _ATOM


@_expr.register
def _call(expr: FunctionCallExpr) -> Tuple[str, int]:
    return f"{_name(expr.function)}({', '.join(_call_arguments(*expr.params))})", _ATOM


@_expr.register
def _math_call(expr: MathCallExpr) -> Tuple[str, int]:
    return f"{expr.function.spelling}({', '.join(expr_to_ppy(arg) for arg in expr.arguments)})", _ATOM


@_expr.register
def _constant(expr: ConstantExpr) -> Tuple[str, int]:
    return expr.constant.spelling, _ATOM


@_expr.register
def _infer(expr: InferExpr) -> Tuple[str, int]:
    call = expr.function
    arguments = [_name(call.function)] + _call_arguments(*call.params)
    return f"infer({', '.join(arguments)})", _ATOM


@_expr.register
def _sample(expr: SampleExpr) -> Tuple[str, int]:
    return f"sample({_name(expr.dist)})", _ATOM


@_expr.register
def _probability(expr: ProbabilityExpr) -> Tuple[str, int]:
    return f"Pr[{expr_to_ppy(expr.cond)}]", _ATOM


@_expr.register
def _expectation(expr: ExpectationExpr) -> Tuple[str, int]:
    return f"Ex[{expr_to_ppy(expr.expr)}]", _ATOM


def expr_to_ppy(expr: Expr) -> str:
    """
    Print an expression in the ``.ppy`` syntax.

    .. doctest::

        >>> from prodigy.language.ppy_parser import parse_ppy_expr
        >>> expr_to_ppy(parse_ppy_expr("not (x == 1) and y ** 2 < -x + 1"))
        'not x == 1 and y ** 2 < -x + 1'
    """
    return _expr(expr)[0]


def _type(typ: Type) -> str:
    if isinstance(typ, NatType):
        if typ.bounds is None:
            return "nat"
        return f"nat[{expr_to_ppy(typ.bounds.lower)}, {expr_to_ppy(typ.bounds.upper)}]"
    names = {BoolType: "bool", RealType: "real", DistributionType: "dist"}
    if type(typ) in names:
        return names[type(typ)]
    raise PpyPrintError(f"{type(typ).__name__} has no .ppy syntax.")


def _constant_type(value: Expr) -> str:
    if isinstance(value, NatLitExpr):
        return ": nat"
    if isinstance(value, RealLitExpr):
        return ": real"
    if isinstance(value, BoolLitExpr):
        return ": bool"
    return ""  # the type annotation is optional


def _indent(text: str) -> str:
    return "\n".join(_INDENT + line if line else line for line in text.split("\n"))


class PpyPrinter:
    """
    Prints instructions, declarations and programs in the ``.ppy`` syntax.

    Subclasses can decorate the text of single instructions and declarations
    (e.g. to add comments) by overriding :meth:`instr` and
    :meth:`decl`; blocks and function bodies are printed through them.
    """

    def expr(self, expr: Expr) -> str:
        """Print an expression."""
        return expr_to_ppy(expr)

    def instr(self, instr: Instr) -> str:
        """Print an instruction (or query)."""
        return _statement(instr, self)

    def decl(self, decl: Decl) -> str:
        """Print a declaration."""
        return _declaration(decl, self)

    def program(self, program: Program) -> str:
        """Print a program, declarations first."""
        lines = [self.decl(decl) for decl in program.declarations]
        lines.extend(self.instr(instr) for instr in program.instructions)
        return "\n".join(lines) + "\n"

    def block(self, instrs: List[Instr]) -> str:
        """Print a block in curly braces."""
        if not instrs:
            return "{ }"
        lines = "\n".join(self.instr(instr) for instr in instrs)
        return "{\n" + _indent(lines) + "\n}"

    def else_branch(self, instrs: List[Instr]) -> str:
        """The ``else`` branch of an ``if`` (empty without one, ``else if`` for a single nested ``if``)."""
        if not instrs:
            return ""
        if len(instrs) == 1 and isinstance(instrs[0], IfInstr):
            text = self.instr(instrs[0])
            if text.startswith("if "):  # nothing printed before the nested if
                return f" else {text}"
        return f" else {self.block(instrs)}"

    def function_body(self, function: Function) -> List[str]:
        """
        The statements of a function body and its ``return``. A local variable is declared at its first assignment
        at the top level of the body, which is where the parser put the assignment of its declaration (the parser
        sets every local variable at its declaration, to 0 without a value); a local variable without such an
        assignment (e.g. of a lowered block declaration) is declared at the top of the body.
        """
        pending = {decl.var: decl.typ for decl in function.declarations[function.parameter_count_or_all():]}
        lines: List[str] = []
        used: Set[str] = set()
        for instr in function.instructions:
            if isinstance(instr, AsgnInstr) and instr.lhs in pending and instr.lhs not in used \
                    and instr.lhs not in names_in(instr.rhs):
                lines.append(f"{_name(instr.lhs)}: {_type(pending.pop(instr.lhs))} = {self.expr(instr.rhs)};")
            else:
                lines.append(self.instr(instr))
            used |= _names_of(instr)
        declared_late = [f"{_name(var)}: {_type(typ)};" for var, typ in pending.items()]
        return declared_late + lines + [f"return {self.expr(function.returns)};"]


def _names_of(instr: Instr) -> Set[str]:
    """The names that ``instr`` and its nested instructions assign or read."""
    names: Set[str] = set()
    for ref in walk_instrs(Walk.DOWN, [instr]):
        if isinstance(ref.val, AsgnInstr):
            names.add(ref.val.lhs)
        names |= names_in(*instr_exprs(ref.val))
    return names


@functools.singledispatch
def _statement(instr: Instr, _printer: PpyPrinter) -> str:
    """Print an instruction or query (one handler per instruction class)."""
    raise PpyPrintError(f"{type(instr).__name__} has no .ppy syntax.")


@_statement.register
def _skip(_instr: SkipInstr, _printer: PpyPrinter) -> str:
    return "skip;"


@_statement.register
def _abort(_instr: AbortInstr, _printer: PpyPrinter) -> str:
    return "abort;"


@_statement.register
def _print(_instr: PrintInstr, _printer: PpyPrinter) -> str:
    return "print;"


@_statement.register
def _assignment(instr: AsgnInstr, printer: PpyPrinter) -> str:
    return f"{_name(instr.lhs)} = {printer.expr(instr.rhs)};"


@_statement.register
def _while(instr: WhileInstr, printer: PpyPrinter) -> str:
    return f"while ({printer.expr(instr.cond)}) {printer.block(instr.body)}"


@_statement.register
def _if(instr: IfInstr, printer: PpyPrinter) -> str:
    return f"if ({printer.expr(instr.cond)}) {printer.block(instr.true)}{printer.else_branch(instr.false)}"


@_statement.register
def _choice(instr: ChoiceInstr, printer: PpyPrinter) -> str:
    return f"{printer.block(instr.lhs)} [{printer.expr(instr.prob)}] {printer.block(instr.rhs)}"


@_statement.register
def _loop(instr: LoopInstr, printer: PpyPrinter) -> str:
    return f"loop({instr.iterations.value}) {printer.block(instr.body)}"


@_statement.register
def _observe(instr: ObserveInstr, printer: PpyPrinter) -> str:
    return f"observe({printer.expr(instr.cond)});"


@_statement.register
def _query_block(instr: QueryInstr, printer: PpyPrinter) -> str:
    return f"query {printer.block(instr.instrs)}"


@_statement.register
def _local_declaration(instr: LocalDeclInstr, printer: PpyPrinter) -> str:
    value = "" if instr.value is None else f" = {printer.expr(instr.value)}"
    return f"{_name(instr.decl.var)}: {_type(instr.decl.typ)}{value};"


_QUERY_KINDS: Dict[type, str] = {ProbabilityQueryInstr: "Pr", ExpectationInstr: "Ex", VarianceInstr: "Var"}


@_statement.register(ProbabilityQueryInstr)
@_statement.register(ExpectationInstr)
@_statement.register(VarianceInstr)
def _query(instr: Union[ProbabilityQueryInstr, ExpectationInstr, VarianceInstr], printer: PpyPrinter) -> str:
    return f"query {_QUERY_KINDS[type(instr)]}[{printer.expr(instr.expr)}];"


@_statement.register
def _covariance(instr: CovarianceInstr, printer: PpyPrinter) -> str:
    return f"query Cov[{printer.expr(instr.lhs)}, {printer.expr(instr.rhs)}];"


@_statement.register
def _plot(instr: PlotInstr, _printer: PpyPrinter) -> str:
    arguments = [_name(instr.var_1.var)]
    if instr.var_2:
        arguments.append(_name(instr.var_2.var))
    if instr.prob:
        arguments.append(_real(instr.prob)[0])
    if instr.term_count:
        arguments.append(str(instr.term_count.value))
    return f"plot({', '.join(arguments)});"


@_statement.register
def _optimize(instr: OptimizationQuery, printer: PpyPrinter) -> str:
    mode = "MAX" if instr.type == OptimizationType.MAXIMIZE else "MIN"
    return f"optimize({printer.expr(instr.expr)}, {_name(instr.parameter)}, {mode});"


@functools.singledispatch
def _declaration(decl: Decl, _printer: PpyPrinter) -> str:
    """Print a declaration (one handler per declaration class)."""
    raise PpyPrintError(f"{type(decl).__name__} has no .ppy syntax.")


@_declaration.register
def _variable_declaration(decl: VarDecl, _printer: PpyPrinter) -> str:
    return f"{_name(decl.var)}: {_type(decl.typ)};"


@_declaration.register
def _constant_declaration(decl: ConstDecl, printer: PpyPrinter) -> str:
    return f"const {_name(decl.var)}{_constant_type(decl.value)} = {printer.expr(decl.value)};"


@_declaration.register
def _parameter_declaration(decl: ParameterDecl, _printer: PpyPrinter) -> str:
    if isinstance(decl.typ, NatType) and decl.typ.bounds is not None:
        raise PpyPrintError("A parameter with bounds has no .ppy syntax.")
    return f"param {_name(decl.var)}: {_type(decl.typ)};"


@_declaration.register
def _function_declaration(decl: FunctionDecl, printer: PpyPrinter) -> str:
    function = decl.body
    parameters = function.declarations[:function.parameter_count_or_all()]
    signature = ", ".join(f"{_name(var.var)}: {_type(var.typ)}" for var in parameters)
    body = "\n".join(printer.function_body(function))
    return f"def {_name(decl.var)}({signature}) -> nat {{\n{_indent(body)}\n}}"


_PRINTER = PpyPrinter()


def instr_to_ppy(instr: Instr) -> str:
    """Print an instruction (or query) in the ``.ppy`` syntax."""
    return _PRINTER.instr(instr)


def program_to_ppy(program: Program) -> str:
    """Print a program in the ``.ppy`` syntax, declarations first."""
    return _PRINTER.program(program)


class _LenientPrinter(PpyPrinter):
    """The ``.ppy`` printer for messages: an expression without a ``.ppy`` form (an internal one, such as a
    substitution or a negative literal) is written as engine text."""

    def expr(self, expr: Expr) -> str:
        try:
            return expr_to_ppy(expr)
        except PpyPrintError:
            return to_engine_text(expr)


_LENIENT = _LenientPrinter()


@functools.singledispatch
def _node_text(node: object) -> str:
    raise PpyPrintError(f"{type(node).__name__} has no .ppy syntax.")


@_node_text.register
def _expression_text(node: ExprClass) -> str:
    if not isinstance(node, get_args(Expr)):  # a private helper node of a transformation
        raise PpyPrintError(f"{type(node).__name__} has no .ppy syntax.")
    return _LENIENT.expr(cast(Expr, node))


@_node_text.register
def _instruction_text(node: InstrClass) -> str:
    return _LENIENT.instr(cast(Instr, node))


@_node_text.register
def _declaration_text(node: DeclClass) -> str:
    return _LENIENT.decl(cast(Decl, node))


@_node_text.register
def _program_text(node: Program) -> str:
    return _LENIENT.program(node).rstrip("\n")


@_node_text.register
def _type_text(node: TypeClass) -> str:
    return _type(cast(Type, node))


@_node_text.register
def _binop_text(node: Binop) -> str:
    return _BINOPS[node][0]


@_node_text.register
def _unop_text(node: Unop) -> str:
    return _UNOPS[node][0]


@_node_text.register
def _function_text(node: Function) -> str:
    return "\n".join(_LENIENT.function_body(node))


def node_to_ppy(node: object) -> str:
    """
    ``str()`` of every node of the AST (installed by :mod:`prodigy.language`) in the ``.ppy`` syntax: an expression,
    instruction, declaration, program, type (``nat[0, 5]``), operator (``==``, ``not``) or function (its body: the
    statements and ``return``). Expressions without a ``.ppy`` form are written as engine text
    (:class:`_LenientPrinter`); a node that has none at all (a name that is a ``.ppy`` keyword) gives its ``repr``.

    .. doctest::

        >>> from prodigy.language.ast import Binop, BoolType
        >>> node_to_ppy(Binop.EQ), node_to_ppy(BoolType())
        ('==', 'bool')
    """
    try:
        return _node_text(node)
    except PpyPrintError:
        return repr(node)


def spell(node: Union[Expr, Instr]) -> str:
    """An expression or instruction as ``.ppy`` text, for output to the user (the same as :func:`str`)."""
    return node_to_ppy(node)
