"""
-------------------------------------
The normal form of result expressions
-------------------------------------

Results (masses, expected values, coefficients, closed forms) come from an engine as expressions of the language
(``to_expression`` of each engine). Each engine writes them in its own canonical form, and the canonical forms of
two engines differ in the order of terms and factors, in where they put signs and numbers, and in how they write a
reciprocal (``x^(-1)``, ``1/x``). :func:`normal_form` removes these differences without any computer algebra, so
that both engines print the same text for the same canonical form (decided for #572, PR 7b):

- sums and products are flattened; equal terms are added and equal factors multiplied (``x*x`` is ``x ** 2``);
- the numbers of a term are folded into one rational coefficient; a term with a negative coefficient is
  subtracted (``1 - x``), the first one negated (``-x + y`` is written ``-x + y``, not ``0 - x + y``);
- a factor with a negative exponent goes to the denominator (``x / (1 - y)``);
- a sum that is a factor of a product (``(1 - x) / (4 - 4*x + x ** 2)``) is made primitive with a positive first
  term: its rational content and the sign of its first term move into the coefficient. GiNaC writes
  ``c*(a-b)^k`` as ``(-1)^k*c*(b-a)^k`` depending on the order in which its symbols were created; SymPy does not;
- a number times a single sum is multiplied out (``2*(1 - x)`` is ``2 - 2*x``), as both engines' canonical forms
  have expanded numerators;
- terms are ordered by their degree in the names (numbers and constants first), then by their factors; factors by
  a fixed order of their kinds (``pi``, function calls, roots, names, powers, sums) and then by name; the
  arguments of ``min`` and ``max`` are sorted.

The normal form never expands a product of sums, never cancels and never combines fractions: two expressions that
are equal only after such a rewrite stay different (the engines' ``canonical`` does that, before printing).
Powers are only merged where that is valid for every real value: ``x ** a * x ** b`` is ``x ** (a + b)`` and
``(c * x) ** k`` is ``c ** k * x ** k`` for an integer ``k``; a non-integer power of anything but a name, a
constant or a call stays as it is (``(x ** 2) ** (1/2)`` is not ``x``).

Only arithmetic expressions are accepted: literals, names, ``+ - * / **``, unary minus, the mathematical functions
and ``pi`` (:class:`~prodigy.language.ast.MathCallExpr`, :class:`~prodigy.language.ast.ConstantExpr`) and ``∞``.
An expression with ``∞`` is evaluated in the extended reals (names are finite reals): ``x + ∞`` is ``∞``, ``1/∞``
is ``0``; an operation whose value is undefined (``∞ - ∞``, ``0 * ∞``) or depends on a sign that is not a number
(``p * ∞``) raises :class:`UndefinedValue`, so ``∞`` is never treated as a symbol (``∞ - ∞`` is not ``0``).
The module uses no computer algebra and no floating-point numbers.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from decimal import Decimal
from fractions import Fraction
from functools import reduce
from typing import Dict, Iterable, Iterator, List, Optional, Tuple

from prodigy.language.ast import (Binop, BinopExpr, Constant, ConstantExpr, Expr, MathCallExpr, MathFunction,
                                  NatLitExpr, RealLitExpr, Unop, UnopExpr, VarExpr)

__all__ = ["normal_form", "constant_value", "is_zero", "NotArithmetic", "UndefinedValue", "size", "max_exponent",
           "subexpressions"]


class NotArithmetic(ValueError):
    """The expression is not an arithmetic expression (e.g. a comparison or a distribution)."""


class UndefinedValue(NotArithmetic):
    """An operation on ``∞`` whose value is undefined (``∞ - ∞``, ``0 * ∞``, ``∞ / ∞``) or depends on a sign that
    is not decided here (``p * ∞``)."""


# The ranks of the kinds of factors, in their order in a product
_CONSTANT, _CALL, _ROOT, _NAME, _SYMBOLIC_POWER, _SUM = range(6)

AtomKey = Tuple[int, str, Tuple["SumKey", ...], Fraction]
ProductKey = Tuple[Fraction, Tuple[Tuple[AtomKey, Fraction], ...]]
SumKey = Tuple[Tuple[ProductKey, Fraction], ...]


@dataclass(frozen=True)
class _Atom:
    """A factor of a product without its exponent: a name, ``pi``, ``∞``, a call, a root or power of a compound
    base, or a sum. ``children`` are the arguments (calls), the base (roots), the base and the exponent (symbolic
    powers) or the sum itself; ``exponent`` is the exponent of a root."""

    rank: int
    name: str = ""
    children: Tuple["_Sum", ...] = ()
    exponent: Fraction = Fraction(0)
    key: AtomKey = field(init=False, compare=False, repr=False)

    def __post_init__(self) -> None:
        object.__setattr__(self, "key", (self.rank, self.name, tuple(child.key for child in self.children),
                                         self.exponent))

    def __hash__(self) -> int:
        return hash(self.key)

    def __eq__(self, other: object) -> bool:
        return isinstance(other, _Atom) and self.key == other.key


Product = Tuple[Tuple[_Atom, Fraction], ...]
"""The factors of a term, sorted by their atoms, each atom once, no exponent 0."""


def _product_key(product: Product) -> ProductKey:
    """Terms are ordered by their degree in the names, then by their factors."""
    degree = sum((exponent for atom, exponent in product if atom.rank == _NAME), Fraction(0))
    return degree, tuple((atom.key, e) for atom, e in product)


@dataclass(frozen=True)
class _Sum:
    """A sum of terms: rational coefficients (never 0) of products, sorted by :func:`_product_key`."""

    terms: Tuple[Tuple[Product, Fraction], ...]
    key: SumKey = field(init=False, compare=False, repr=False)

    def __post_init__(self) -> None:
        object.__setattr__(self, "key", tuple((_product_key(p), c) for p, c in self.terms))

    def __hash__(self) -> int:
        return hash(self.key)

    def __eq__(self, other: object) -> bool:
        return isinstance(other, _Sum) and self.key == other.key

    def constant(self) -> Optional[Fraction]:
        """The value if this sum is a number."""
        if not self.terms:
            return Fraction(0)
        if len(self.terms) == 1 and not self.terms[0][0]:
            return self.terms[0][1]
        return None

    def single(self) -> Optional[Tuple[Product, Fraction]]:
        """The term if this sum has exactly one."""
        return self.terms[0] if len(self.terms) == 1 else None


def _sum(terms: Iterable[Tuple[Product, Fraction]]) -> _Sum:
    """The sum of ``terms`` (equal products added, zeros dropped, sorted)."""
    collected: Dict[Product, Fraction] = {}
    for product, coefficient in terms:
        collected[product] = collected.get(product, Fraction(0)) + coefficient
    kept = [(product, coefficient) for product, coefficient in collected.items() if coefficient != 0]
    kept.sort(key=lambda term: _product_key(term[0]))
    return _Sum(tuple(kept))


def _number(value: Fraction) -> _Sum:
    return _sum([((), value)])


def _times_products(left: Product, right: Product) -> Product:
    exponents: Dict[_Atom, Fraction] = dict(left)
    for atom, exponent in right:
        exponents[atom] = exponents.get(atom, Fraction(0)) + exponent
    return tuple(sorted(((a, e) for a, e in exponents.items() if e != 0), key=lambda factor: factor[0].key))


def _term(product: Product, coefficient: Fraction) -> _Sum:
    """One term, where a number times a single sum is multiplied out."""
    if coefficient == 0:
        return _number(Fraction(0))
    if len(product) == 1 and product[0][0].rank == _SUM and product[0][1] == 1:
        (inner,) = product[0][0].children
        return _sum((p, c * coefficient) for p, c in inner.terms)
    return _Sum(((product, coefficient),))


def _add(left: _Sum, right: _Sum) -> _Sum:
    return _sum(left.terms + right.terms)


def _primitive(value: _Sum) -> Tuple[Fraction, _Sum]:
    """``(c, s)`` with ``value == c * s``, ``s`` with coprime integer coefficients and a positive first term."""
    numerators = [c.numerator for _, c in value.terms]
    denominators = [c.denominator for _, c in value.terms]
    gcd = reduce(_gcd, numerators)
    lcm = reduce(lambda a, b: a * b // _gcd(a, b), denominators)
    content = Fraction(gcd, lcm)
    if value.terms[0][1] < 0:
        content = -content
    return content, _Sum(tuple((p, c / content) for p, c in value.terms))


def _gcd(a: int, b: int) -> int:
    while b:
        a, b = b, a % b
    return abs(a)


def _sum_factor(value: _Sum, exponent: Fraction) -> Tuple[Fraction, Product]:
    """A sum with two or more terms to the integer power ``exponent``: its content to that power, and the factor."""
    content, primitive = _primitive(value)
    return content ** int(exponent), ((_Atom(_SUM, children=(primitive,)), exponent),)


def _as_factor(value: _Sum) -> Tuple[Fraction, Product]:
    """``value`` as a coefficient times a product (a sum with two or more terms becomes one factor)."""
    single = value.single()
    if single is not None:
        return single[1], single[0]
    if not value.terms:
        return Fraction(0), ()
    return _sum_factor(value, Fraction(1))


def _times(left: _Sum, right: _Sum) -> _Sum:
    left_constant, right_constant = left.constant(), right.constant()
    if left_constant is not None:
        return _sum((p, c * left_constant) for p, c in right.terms)
    if right_constant is not None:
        return _sum((p, c * right_constant) for p, c in left.terms)
    left_coefficient, left_product = _as_factor(left)
    right_coefficient, right_product = _as_factor(right)
    return _term(_times_products(left_product, right_product), left_coefficient * right_coefficient)


def _integer_power(base: _Sum, exponent: int) -> _Sum:
    if exponent == 0:
        return _number(Fraction(1))
    single = base.single()
    if not base.terms:
        if exponent < 0:
            raise ZeroDivisionError("0 to a negative power")
        return base
    if single is not None:
        product, coefficient = single
        return _term(tuple((atom, e * exponent) for atom, e in product), coefficient ** exponent)
    content, product = _sum_factor(base, Fraction(exponent))
    return _term(product, content)


def _exact_root(value: Fraction, exponent: Fraction) -> Optional[Fraction]:
    """``value ** exponent`` if it is rational (``value >= 0``), else None."""
    if value < 0:
        return None
    root = Fraction(_integer_root(value.numerator, exponent.denominator) or 0,
                    _integer_root(value.denominator, exponent.denominator) or 1)
    if root ** exponent.denominator != value:
        return None
    return root ** exponent.numerator


def _integer_root(value: int, degree: int) -> Optional[int]:
    """The ``degree``-th root of ``value >= 0`` if it is an integer."""
    low, high = 0, 1
    while high ** degree < value:
        high *= 2
    while low < high:
        middle = (low + high) // 2
        if middle ** degree < value:
            low = middle + 1
        else:
            high = middle
    return low if low ** degree == value else None


def _power(base: _Sum, exponent: _Sum) -> _Sum:
    value = exponent.constant()
    if value is None:
        return _term(((_Atom(_SYMBOLIC_POWER, children=(base, exponent)), Fraction(1)),), Fraction(1))
    if value.denominator == 1:
        return _integer_power(base, int(value))
    constant = base.constant()
    if constant is not None:
        root = _exact_root(constant, value)
        if root is not None:
            return _number(root)
    single = base.single()
    if single is not None and single[1] == 1 and len(single[0]) == 1 and single[0][0][1] == 1 \
            and single[0][0][0].rank in (_NAME, _CONSTANT, _CALL):
        return _term(((single[0][0][0], value),), Fraction(1))
    sign = Fraction(1) if value > 0 else Fraction(-1)
    return _term(((_Atom(_ROOT, children=(base,), exponent=abs(value)), sign),), Fraction(1))


def _fraction(expr: RealLitExpr) -> Fraction:
    value = expr.value
    return value if isinstance(value, Fraction) else Fraction(Decimal(value))


def _normal(expr: Expr) -> _Sum:  # pylint: disable=too-many-return-statements
    if isinstance(expr, NatLitExpr):
        return _number(Fraction(expr.value))
    if isinstance(expr, RealLitExpr):
        if expr.is_infinite():  # pragma: no cover - _extended evaluates every expression with ∞
            raise UndefinedValue("∞ is not a term of a sum")
        return _number(_fraction(expr))
    if isinstance(expr, VarExpr):
        return _term(((_Atom(_NAME, expr.var), Fraction(1)),), Fraction(1))
    if isinstance(expr, ConstantExpr):
        return _term(((_Atom(_CONSTANT, expr.constant.spelling), Fraction(1)),), Fraction(1))
    if isinstance(expr, MathCallExpr):
        arguments = tuple(_normal(argument) for argument in expr.arguments)
        if expr.function.is_extremum:
            arguments = tuple(sorted(set(arguments), key=lambda argument: argument.key))
            if len(arguments) == 1:
                return arguments[0]
        return _term(((_Atom(_CALL, expr.function.spelling, arguments), Fraction(1)),), Fraction(1))
    if isinstance(expr, UnopExpr) and expr.operator == Unop.MINUS:
        return _times(_number(Fraction(-1)), _normal(expr.expr))
    if isinstance(expr, BinopExpr):
        return _binary(expr)
    raise NotArithmetic(f"{type(expr).__name__} is not an arithmetic expression.")


_CHAINS = {Binop.PLUS: (Binop.PLUS, Binop.MINUS), Binop.MINUS: (Binop.PLUS, Binop.MINUS),
           Binop.TIMES: (Binop.TIMES, Binop.DIVIDE), Binop.DIVIDE: (Binop.TIMES, Binop.DIVIDE)}
"""The left-associative operators of one level: a long sum or product of a result is a chain of them."""


def _binary(expr: BinopExpr) -> _Sum:
    if expr.operator in _CHAINS:
        # a chain is walked in a loop, so that its length is not bounded by the recursion limit
        links: List[BinopExpr] = []
        left: Expr = expr
        while isinstance(left, BinopExpr) and left.operator in _CHAINS[expr.operator]:
            links.append(left)
            left = left.lhs
        if expr.operator in (Binop.PLUS, Binop.MINUS):
            # the terms of a sum are collected and sorted once: adding them one by one would take quadratic time
            terms = list(_normal(left).terms)
            for link in reversed(links):
                sign = Fraction(1) if link.operator == Binop.PLUS else Fraction(-1)
                terms.extend((p, sign * c) for p, c in _normal(link.rhs).terms)
            return _sum(terms)
        value = _normal(left)
        for link in reversed(links):
            value = _link(link.operator, value, _normal(link.rhs))
        return value
    return _link(expr.operator, _normal(expr.lhs), _normal(expr.rhs))


def _link(operator: Binop, left: _Sum, right: _Sum) -> _Sum:
    """``left operator right`` of two normal forms."""
    if operator == Binop.PLUS:
        return _add(left, right)
    if operator == Binop.MINUS:
        return _add(left, _times(_number(Fraction(-1)), right))
    if operator == Binop.TIMES:
        return _times(left, right)
    if operator == Binop.DIVIDE:
        if right.constant() == 0:
            raise ZeroDivisionError("division by 0")
        return _times(left, _power(right, _number(Fraction(-1))))
    if operator == Binop.POWER:
        return _power(left, right)
    raise NotArithmetic(f"The operator {operator} is not arithmetic.")


# --- back to the AST


def _literal(value: Fraction) -> Expr:
    """A non-negative number as a literal: ``3`` or ``3/4``."""
    if value.denominator == 1:
        return NatLitExpr(value.numerator)
    return RealLitExpr(value)


def _atom_expr(atom: _Atom) -> Expr:  # pylint: disable=too-many-return-statements
    if atom.rank == _NAME:
        return VarExpr(atom.name)
    if atom.rank == _CONSTANT:
        constant = Constant.named(atom.name)
        assert constant is not None
        return ConstantExpr(constant)
    if atom.rank == _CALL:
        function = MathFunction.named(atom.name)
        assert function is not None
        return MathCallExpr(function, [_sum_expr(argument) for argument in atom.children])
    if atom.rank == _ROOT:
        base = _sum_expr(atom.children[0])
        if atom.exponent == Fraction(1, 2):
            return MathCallExpr(MathFunction.SQRT, [base])
        return BinopExpr(Binop.POWER, base, _literal(atom.exponent))
    if atom.rank == _SYMBOLIC_POWER:
        return BinopExpr(Binop.POWER, _sum_expr(atom.children[0]), _sum_expr(atom.children[1]))
    return _sum_expr(atom.children[0])


def _factor_expr(atom: _Atom, exponent: Fraction) -> Expr:
    """``atom ** exponent`` for a positive exponent."""
    base = _atom_expr(atom)
    if exponent == 1:
        return base
    if exponent.denominator == 2:
        root = MathCallExpr(MathFunction.SQRT, [base])
        return root if exponent.numerator == 1 else BinopExpr(Binop.POWER, root, NatLitExpr(exponent.numerator))
    return BinopExpr(Binop.POWER, base, _literal(exponent))


def _product_expr(factors: List[Expr]) -> Expr:
    return BinopExpr.reduce(Binop.TIMES, factors)


def _term_expr(product: Product, magnitude: Fraction) -> Expr:
    """The term ``magnitude * product`` for ``magnitude > 0``."""
    numerator = [_factor_expr(atom, e) for atom, e in product if e > 0]
    denominator = [_factor_expr(atom, -e) for atom, e in product if e < 0]
    if not numerator and not denominator:
        return _literal(magnitude)
    if magnitude.numerator != 1 or not numerator:
        numerator.insert(0, NatLitExpr(magnitude.numerator))
    if magnitude.denominator != 1:
        denominator.insert(0, NatLitExpr(magnitude.denominator))
    if not denominator:
        return _product_expr(numerator)
    return BinopExpr(Binop.DIVIDE, _product_expr(numerator), _product_expr(denominator))


def _sum_expr(value: _Sum) -> Expr:
    if not value.terms:
        return NatLitExpr(0)
    result: Optional[Expr] = None
    for product, coefficient in value.terms:
        term = _term_expr(product, abs(coefficient))
        if result is None:
            result = term if coefficient > 0 else UnopExpr(Unop.MINUS, term)
        else:
            result = BinopExpr(Binop.PLUS if coefficient > 0 else Binop.MINUS, result, term)
    assert result is not None
    return result


def normal_form(expr: Expr) -> Expr:
    """
    The normal form of the arithmetic expression ``expr`` (see the module). Raises :class:`NotArithmetic` for
    other expressions and ZeroDivisionError for a division by the number 0.

    .. doctest::

        >>> from prodigy.language.ppy_parser import parse_ppy_expr
        >>> from prodigy.language.ppy_printer import expr_to_ppy
        >>> expr_to_ppy(normal_form(parse_ppy_expr("(x - 1) / (-4 + 4*x - x**2)")))
        '(1 - x) / (4 - 4 * x + x ** 2)'
        >>> expr_to_ppy(normal_form(parse_ppy_expr("y*x*2/6 + 1 - 1/2")))
        '1/2 + x * y / 3'
    """
    value = _extended(expr)
    if isinstance(value, int):
        return RealLitExpr.infinity() if value > 0 else UnopExpr(Unop.MINUS, RealLitExpr.infinity())
    return _sum_expr(value)


def constant_value(expr: Expr) -> Optional[Fraction]:
    """The rational number ``expr`` is, if its normal form is one (``1 - 1/3`` is 2/3; ``exp(1)`` is None)."""
    try:
        value = _extended(expr)
    except (NotArithmetic, ZeroDivisionError):
        return None
    return None if isinstance(value, int) else value.constant()


# ---------------------------------------------------------------------------------------
# ∞: the extended reals. A value is a normal form (finite) or the sign of an infinity (+1 or -1).
# ---------------------------------------------------------------------------------------




def _has_infinity(expr: Expr) -> bool:
    return any(isinstance(node, RealLitExpr) and node.is_infinite() for node in subexpressions(expr))


def _sign(value: _Sum, operation: str) -> int:
    """The sign of a finite factor of ``∞`` (a non-zero number)."""
    number = value.constant()
    if number is None:
        raise UndefinedValue(f"{operation}: the sign of the factor of ∞ is not a number")
    if number == 0:
        raise UndefinedValue(f"{operation}: 0 times ∞ is undefined")
    return 1 if number > 0 else -1


def _negated(value: "_Sum | int") -> "_Sum | int":
    return -value if isinstance(value, int) else _times(_number(Fraction(-1)), value)


def _extended_sum(left: "_Sum | int", right: "_Sum | int") -> "_Sum | int":
    if isinstance(left, int) and isinstance(right, int):
        if left != right:
            raise UndefinedValue("∞ - ∞ is undefined")
        return left
    if isinstance(left, int):
        return left
    if isinstance(right, int):
        return right
    return _add(left, right)


def _extended_product(left: "_Sum | int", right: "_Sum | int") -> "_Sum | int":
    if isinstance(left, int) and isinstance(right, int):
        return left * right
    if isinstance(left, int):
        assert not isinstance(right, int)
        return left * _sign(right, "a product")
    if isinstance(right, int):
        return right * _sign(left, "a product")
    return _times(left, right)


def _extended_quotient(left: "_Sum | int", right: "_Sum | int") -> "_Sum | int":
    if isinstance(right, int):
        if isinstance(left, int):
            raise UndefinedValue("∞ / ∞ is undefined")
        return _number(Fraction(0))  # a finite real divided by ±∞
    if isinstance(left, int):
        if right.constant() == 0:
            raise ZeroDivisionError("division by 0")
        return left * _sign(right, "a quotient")
    if right.constant() == 0:
        raise ZeroDivisionError("division by 0")
    return _times(left, _power(right, _number(Fraction(-1))))


def _extended_power(base: "_Sum | int", exponent: "_Sum | int") -> "_Sum | int":
    if isinstance(exponent, int):
        raise UndefinedValue("a power with exponent ∞ is not decided here")
    if isinstance(base, int):
        number = exponent.constant()
        if base < 0 or number is None or number == 0:
            raise UndefinedValue("this power of ∞ is not decided here")
        return 1 if number > 0 else _number(Fraction(0))
    return _power(base, exponent)


def _extended(expr: Expr) -> "_Sum | int":
    """The value of ``expr`` in the extended reals: its normal form, or +1/-1 for ``∞``/``-∞``."""
    if not _has_infinity(expr):
        return _normal(expr)
    if isinstance(expr, RealLitExpr):
        return 1 if expr.value > 0 else -1
    if isinstance(expr, UnopExpr) and expr.operator == Unop.MINUS:
        return _negated(_extended(expr.expr))
    if isinstance(expr, BinopExpr):
        left, right = _extended(expr.lhs), _extended(expr.rhs)
        if expr.operator == Binop.PLUS:
            return _extended_sum(left, right)
        if expr.operator == Binop.MINUS:
            return _extended_sum(left, _negated(right))
        if expr.operator == Binop.TIMES:
            return _extended_product(left, right)
        if expr.operator == Binop.DIVIDE:
            return _extended_quotient(left, right)
        if expr.operator == Binop.POWER:
            return _extended_power(left, right)
    if isinstance(expr, MathCallExpr):
        raise UndefinedValue(f"{expr.function.spelling} of ∞ is not decided here")
    raise NotArithmetic(f"{type(expr).__name__} is not an arithmetic expression.")


def is_zero(expr: Expr) -> bool:
    """Whether the normal form of ``expr`` is ``0`` (False means: not shown to be 0)."""
    return constant_value(expr) == 0


def _children(expr: Expr) -> List[Expr]:
    if isinstance(expr, BinopExpr):
        return [expr.lhs, expr.rhs]
    if isinstance(expr, UnopExpr):
        return [expr.expr]
    if isinstance(expr, MathCallExpr):
        return list(expr.arguments)
    return []


def subexpressions(expr: Expr) -> Iterator[Expr]:
    """``expr`` and its subexpressions (of an arithmetic expression), outermost first, each before its
    children (in a loop: a long sum is no deep recursion)."""
    stack = [expr]
    while stack:
        node = stack.pop()
        yield node
        stack.extend(reversed(_children(node)))


def size(expr: Expr) -> int:
    """The number of nodes of the arithmetic expression ``expr`` (for the bounds of the canonical form)."""
    return sum(1 for _ in subexpressions(expr))


def max_exponent(expr: Expr) -> int:
    """The largest natural-number exponent of a power in ``expr`` (0 without powers)."""
    return max((node.rhs.value for node in subexpressions(expr)
                if isinstance(node, BinopExpr) and node.operator == Binop.POWER and isinstance(node.rhs, NatLitExpr)),
               default=0)
