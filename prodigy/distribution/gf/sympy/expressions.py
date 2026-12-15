"""
SymPy expressions of generating functions for the SymPy engine (#511): parsing, cancellation, values and limits at
1, Taylor coefficients and the terms of polynomials.
"""
from __future__ import annotations

import functools
from fractions import Fraction
import operator
from typing import AbstractSet, Callable, Dict, FrozenSet, Iterator, List, Optional, Tuple, Union, get_args

import sympy

from prodigy.distribution import result
from prodigy.distribution.engine_text import parse_engine_text
from prodigy.distribution.result import Result
from prodigy.language import (Binop, BinopExpr, Constant, ConstantExpr, Expr, FunctionCallExpr, MathCallExpr,
                              MathFunction, NatLitExpr, RealLitExpr, Unop, UnopExpr, VarExpr)
from prodigy.language.engine_text import engine_text_of
from prodigy.util.time_limit import TimeLimitReached, time_limit
from prodigy.distribution.gf.rules.equality import decide_equal
from prodigy.distribution.gf.rules.rational_series import rational_taylor_coefficients
from prodigy.distribution.gf.rules.value_at_one import _UNDEFINED_VALUES, _cancel, _continuous_at_one


_ARITHMETIC: Dict[Binop, Callable[[sympy.Expr, sympy.Expr], sympy.Expr]] = {
    Binop.PLUS: operator.add, Binop.MINUS: operator.sub, Binop.TIMES: operator.mul, Binop.DIVIDE: operator.truediv,
    Binop.POWER: operator.pow, Binop.MODULO: operator.mod}
"""The arithmetic operators of expressions read into SymPy (:func:`_parse_to_sympy`)."""

_MATH_FUNCTIONS: Dict[MathFunction, Callable[..., sympy.Expr]] = {
    MathFunction.EXP: sympy.exp, MathFunction.LOG: sympy.log, MathFunction.SQRT: sympy.sqrt,
    MathFunction.SIN: sympy.sin, MathFunction.COS: sympy.cos, MathFunction.TAN: sympy.tan,
    MathFunction.MIN: sympy.Min, MathFunction.MAX: sympy.Max}
"""The mathematical functions of expressions in SymPy (:func:`_parse_to_sympy`)."""

_CONSTANTS: Dict[Constant, sympy.Expr] = {Constant.PI: sympy.pi}
"""The named constants of expressions in SymPy (:func:`_parse_to_sympy`)."""


def _has_radical(function: sympy.Expr) -> bool:
    """Whether ``function`` has a power with a non-integer exponent, e.g. a square root, or an exponential
    (``exp(7*x - 7)`` of a Poisson distribution)."""
    return any(not power.exp.is_Integer for power in function.atoms(sympy.Pow)) or function.has(sympy.exp)


@functools.lru_cache(maxsize=1024)
def _is_finite_function(function: sympy.Expr, variables: FrozenSet[sympy.Symbol]) -> bool:
    """The finiteness heuristic of the constructor: ``function`` is a polynomial in ``variables``
    once cancelled. Cancelling is expensive on large closed forms, and the analysis builds many
    distributions with the same function (every ``copy`` repeats the heuristic for a flag that is False),
    so the result is cached; it depends only on the arguments.

    The function is cancelled to ``f/g`` in lowest terms (:func:`_cancel`). If ``g`` contains a variable,
    ``g`` does not divide ``f``, so the function is no polynomial; else it is ``f/g`` with a constant ``g``,
    a polynomial iff ``f`` is one (this is what ratsimp, used before, decided after a second, expensive
    cancellation).

    The subexpressions that are not rational (``I``, ``sqrt(3)``, ``exp(1/2)``, the constants of a
    roots-of-unity filter) are replaced by fresh symbols first, so that the cancellation works over the
    rationals instead of an algebraic or transcendental extension, which can take minutes (Prodigy#472).
    A polynomial in the variables with symbolic constants stays one when the constants are
    substituted back, so the answer True is exact; the relations between the constants (``I**2 = -1``) are
    not used, so a function that is a polynomial only because of them may be reported as not finite, the
    conservative answer of this heuristic.

    A function with an exponential of a variable (Poisson distributions and their residue classes) is not
    cancelled: cancelling would treat each exponential as a further generator, slowly (many of them after a
    roots-of-unity filter). Its exponentials are split into products (``exp(5*x - 5)`` into
    ``exp(5*x)*exp(-5)``), so that equal factors cancel in products and quotients (``x**3*exp(5*x - 5)/exp(5*x -
    5)``); it is finite if that leaves a polynomial. Otherwise the answer is the conservative one (exponentials
    that would cancel only in sums, e.g. ``exp(x)*(1 + y) - exp(x)*y``, are not found).
    """
    if function.is_polynomial(*variables):
        return True
    if any(power.args[0].free_symbols & variables for power in function.atoms(sympy.exp)):
        # exp(5*x - 5) is split into exp(5*x)*exp(-5), so that equal exponentials cancel in products and quotients
        split = sympy.expand_power_exp(function)
        return bool(split.is_polynomial(*variables))
    numerator, denominator = _cancel(function).as_numer_denom()
    if denominator.free_symbols & variables:
        return False
    return bool(numerator.is_polynomial(*variables))


@functools.lru_cache(maxsize=1024)
def _limit_at_one(function: sympy.Expr, variable: sympy.Symbol) -> sympy.Expr:
    """The limit of ``function`` as ``variable`` tends to 1 from below, i.e. the variable marginalised
    out of a closed form. The analysis marginalises the same function several times, so the result is
    cached; it depends only on the arguments.

    SymPy's ``limit`` returns small expressions, and later steps rely on that (substituting into the
    uncancelled function let them grow, #272). But it may hang on unsimplified forms with a removable
    singularity at 1, e.g. after ``unif`` (#274), also when another variable is marginalised. For such
    forms (:func:`_denominator_vanishes_at_ones`) the function is cancelled. If that removed every such
    denominator (the singularity was removable) and the cancelled form is provably continuous at 1
    (:func:`_continuous_at_one`) and finite there, its value is the limit. Otherwise (e.g. the genuine
    pole of ``1/(1 - c)``, whose form the later positivity checks expect) ``limit`` is used as before.
    """
    if variable not in function.free_symbols:
        return function
    if not _denominator_vanishes_at_ones(function):
        return function.limit(variable, 1, "-")
    if _regular_in_at_one(function, variable) and _continuous_at_one(function, variable):
        value = function.subs(variable, 1)
        if not value.has(*_UNDEFINED_VALUES):
            return value
    cancelled = _cancel(function)
    if not _denominator_vanishes_at_ones(cancelled) and _continuous_at_one(cancelled, variable):
        value = cancelled.subs(variable, 1)
        if not value.has(*_UNDEFINED_VALUES):
            return value
    return function.limit(variable, 1, "-")


def _regular_in_at_one(function: sympy.Expr, variable: sympy.Symbol) -> bool:
    """True only if every denominator of `function` that depends on `variable` is a product whose factors
    with `variable` are provably nonzero when every symbol is 1.

    The other factors do not depend on `variable`: they divide the function for every value of `variable`, so
    they cannot make it singular in `variable` (where they are zero, the function is undefined for every
    value of `variable`). This is the class of closed forms that are singular at 1 only in other variables,
    e.g. a normalised `unif` or observation in another variable, multiplied by exponentials of the
    marginalised one. For them the limit in `variable` is the substitution (with
    :func:`_continuous_at_one`), without cancelling the whole function first, which takes minutes on sums of
    many exponential constants (#486)."""
    ones: Dict[sympy.Symbol, int] = {}
    for power in function.atoms(sympy.Pow):
        base, exponent = power.args
        if not exponent.is_negative or variable not in base.free_symbols:
            continue
        for factor in sympy.Mul.make_args(sympy.factor_terms(base)):
            if variable not in factor.free_symbols:
                continue
            for symbol in factor.free_symbols:
                ones.setdefault(symbol, 1)
            if factor.subs(ones).is_zero is not False:
                return False
    return True


def _denominator_vanishes_at_ones(function: sympy.Expr) -> bool:
    """Whether some negative power in `function` has a base that is 0 when every symbol is 1, like the
    `(z - 1)` of an unsimplified `unif`. Only then does `_limit_at_one` cancel first; this is a choice of the
    method, not a soundness condition."""
    for power in function.atoms(sympy.Pow):
        base, exponent = power.args
        if exponent.is_negative and base.free_symbols \
                and base.subs({symbol: 1 for symbol in base.free_symbols}) == 0:
            return True
    return False


Term = Tuple[sympy.Expr, sympy.Expr]
"""A term of a power series: its coefficient and its monomial."""

SympyInput = Union[str, int, float, Fraction, Expr, sympy.Basic]
"""What :func:`_parse_to_sympy` reads: text, a number, a program expression or a SymPy object (returned as it is)."""


def _term_generator(function: sympy.Poly) -> Iterator[Term]:
    assert isinstance(function,
                      sympy.Poly), "Terms can only be generated for finite GF"
    # `terms()` lists the monomials in decreasing lex order; the states come in increasing order. One pass,
    # instead of repeatedly subtracting the smallest term from the polynomial (quadratic in the number of terms).
    for monomial, coefficient in reversed(function.terms()):
        if coefficient == 0:
            continue
        yield coefficient, sympy.Mul(*(gen ** power for gen, power in zip(function.gens, monomial, strict=True)))


def _parse_to_sympy(expr: SympyInput, real: bool = True, **kwargs: bool) -> sympy.Expr:
    """
    Parses something (`float`s, `bool`s, `Fraction`s, program `Expr`s, anything that can be converted to a valid
    string) to a sympy expression. Can convert a program expression faster than passing it as a string to sympy.
    Also will correctly determine if something is a symbol or a function (e.g., if we have a variable called `exp` or
    `log`). All symbols are given the assumptions that they are real unless specified otherwise.
    """

    # first we cover some cases that we can handle faster than by parsing a string
    if getattr(expr, '__sympy__', None):
        return expr
    if isinstance(expr, (float, bool, Fraction)):
        return sympy.S(expr, rational=True, **kwargs)

    s: sympy.Expr

    def get_function(name: str) -> Callable[..., sympy.Expr]:
        functions = {'sum': sum}
        if name in functions:
            return functions[name]
        return getattr(sympy, name)

    if isinstance(expr, get_args(Expr)):

        def probably_to_sympy(prob_expr: Expr) -> sympy.Expr:
            if isinstance(prob_expr, VarExpr):
                return _sympy_symbol(prob_expr.var, real, **kwargs)
            if isinstance(prob_expr, NatLitExpr):
                return sympy.Integer(prob_expr.value)
            if isinstance(prob_expr, RealLitExpr):
                if prob_expr.is_infinite():
                    return sympy.oo if prob_expr.value > 0 else -sympy.oo
                frac = prob_expr.to_fraction()
                return sympy.Rational(frac.numerator, frac.denominator)
            if isinstance(prob_expr, FunctionCallExpr):
                if len(prob_expr.params[1]) != 0:
                    raise ValueError(
                        f'Cannot parse function with named parameters: {prob_expr}'
                    )
                return get_function(prob_expr.function)(
                    *map(probably_to_sympy, prob_expr.params[0]))
            if isinstance(prob_expr, MathCallExpr):
                return _MATH_FUNCTIONS[prob_expr.function](*map(probably_to_sympy, prob_expr.arguments))
            if isinstance(prob_expr, ConstantExpr):
                return _CONSTANTS[prob_expr.constant]
            if isinstance(prob_expr, UnopExpr) and prob_expr.operator == Unop.MINUS:
                return -probably_to_sympy(prob_expr.expr)
            if isinstance(prob_expr, BinopExpr) and prob_expr.operator in (Binop.PLUS, Binop.MINUS):
                # a whole chain of sums at once: adding term by term re-sorts the growing sum each time, which is
                # quadratic in the number of terms (a canonical form with thousands of terms took seconds)
                return sympy.Add(*(term if sign else -term
                                   for term, sign in _chain_operands(prob_expr, probably_to_sympy)))
            if isinstance(prob_expr, BinopExpr) and prob_expr.operator == Binop.TIMES:
                return sympy.Mul(*(factor for factor, _ in _chain_operands(prob_expr, probably_to_sympy)))
            if isinstance(prob_expr, BinopExpr):
                if prob_expr.operator not in _ARITHMETIC:
                    raise ValueError(f'Unsupported operand: {prob_expr.operator}')
                return _ARITHMETIC[prob_expr.operator](probably_to_sympy(prob_expr.lhs),
                                                       probably_to_sympy(prob_expr.rhs))
            raise ValueError(f'Unsupported expression type: {prob_expr}')

        s = probably_to_sympy(expr)

    else:
        s = parse_engine_text(engine_text_of(expr), rational=True,
                              symbol=lambda name: _sympy_symbol(name, real, **kwargs))
    return s


def _chain_operands(expr: BinopExpr,
                    convert: Callable[[Expr], sympy.Expr]) -> List[Tuple[sympy.Expr, bool]]:
    """The operands of the chain of ``expr``'s operator, converted by ``convert``, each with its sign (False for a
    subtracted term). A chain is a sum (``+`` and ``-``) or a product (``*``), nested to either side; it is walked
    without recursion, so a long left fold does not reach the recursion limit."""
    additive = expr.operator in (Binop.PLUS, Binop.MINUS)
    operands: List[Tuple[sympy.Expr, bool]] = []
    stack: List[Tuple[Expr, bool]] = [(expr, True)]
    while stack:
        node, sign = stack.pop()
        if isinstance(node, BinopExpr) and (node.operator in (Binop.PLUS, Binop.MINUS) if additive
                                            else node.operator == Binop.TIMES):
            # the right operand first, so that the left one is popped (and converted) first
            stack.append((node.rhs, sign if node.operator != Binop.MINUS else not sign))
            stack.append((node.lhs, sign))
        else:
            operands.append((convert(node), sign))
    return operands


def _sympy_symbol(name: str, real: bool = True, **kwargs: bool) -> sympy.Symbol:
    """
    Creates a real sympy Symbol.
    
    Note that `sympy.Symbol('x') == sympy.Symbol('x', real=True)` evaluates to false, as variables
    with the same name but different domains are not considered equal by sympy.
    """
    return sympy.Symbol(name, real=real, **kwargs)


def _polynomial_coefficients(function: sympy.Expr, variable: sympy.Symbol, count: int) -> List[sympy.Expr]:
    """
    The coefficients of `variable`^0, ..., `variable`^(count-1) of the polynomial `function` (other symbols are
    constants), read off its expanded terms. Unlike a `Poly`, this never builds the dense list of all
    coefficients, which is huge for sparse polynomials of high degree such as the x**(2**k) of a doubled
    variable (#224).
    """
    coefficients = [sympy.Integer(0)] * count
    for term in sympy.Add.make_args(sympy.expand(function)):
        coefficient, power = term.as_independent(variable, as_Add=False)
        exponent = power.as_coeff_exponent(variable)[1] if power != 1 else 0
        if exponent < count:
            coefficients[int(exponent)] += coefficient
    return coefficients


def _taylor_coefficient_by_limit(function: sympy.Expr, variable: sympy.Symbol, index: int) -> sympy.Expr:
    """The coefficient of `variable`^`index` in the power series of `function`, via derivatives and a limit."""
    return (function.diff(variable, index) / sympy.factorial(index)).limit(variable, 0, '-')


def _taylor_coefficient(function: sympy.Expr, variable: sympy.Symbol, index: int) -> sympy.Expr:
    """
    The coefficient of `variable`^`index` in the power series of `function`: exactly from the recursion for
    rational functions (see `rational_series`), otherwise via derivatives and a limit.
    """
    coefficients = rational_taylor_coefficients(function, variable, index + 1)
    if coefficients is None:
        return _taylor_coefficient_by_limit(function, variable, index)
    return coefficients[index] if index < len(coefficients) else sympy.Integer(0)


def provably_equal(lhs: sympy.Expr, rhs: sympy.Expr) -> bool:
    """Decides ``lhs == rhs`` such that True is backed by a symbolic proof (see :func:`decide_equal`)."""
    return decide_equal(lhs, rhs) is True


# --- results as expressions of the language (#572, PR 7b)

_SYMPY_FUNCTIONS = {sympy.exp: "exp", sympy.log: "log", sympy.sin: "sin", sympy.cos: "cos", sympy.tan: "tan",
                    sympy.Min: "min", sympy.Max: "max"}
"""The SymPy functions that the language has, by their names in the language."""


def _to_expression(expr: sympy.Basic, names: AbstractSet[str]) -> Expr:  # pylint: disable=too-many-return-statements
    """``expr`` as an expression of the language; raises :class:`Unrepresentable` naming what it cannot write."""
    if isinstance(expr, sympy.Integer):
        return result.integer(int(expr))
    if isinstance(expr, sympy.Rational):
        return result.rational(int(expr.p), int(expr.q))
    if isinstance(expr, sympy.Float):
        raise result.Unrepresentable("float")
    if expr is sympy.oo or expr is sympy.S.NegativeInfinity:
        return result.infinity(expr is sympy.oo)
    if expr is sympy.E:
        return result.call("exp", [NatLitExpr(1)])
    if expr is sympy.pi:
        return result.pi(names)
    if isinstance(expr, sympy.Symbol):
        return result.name(expr.name)
    if isinstance(expr, sympy.Add):
        return result.chain(Binop.PLUS, [_to_expression(arg, names) for arg in expr.args])
    if isinstance(expr, sympy.Mul):
        return result.chain(Binop.TIMES, [_to_expression(arg, names) for arg in expr.args])
    if isinstance(expr, sympy.Pow):
        return result.power(_to_expression(expr.base, names), _to_expression(expr.exp, names))
    if isinstance(expr, sympy.Function) and expr.func in _SYMPY_FUNCTIONS:
        return result.call(_SYMPY_FUNCTIONS[expr.func], [_to_expression(arg, names) for arg in expr.args])
    raise result.Unrepresentable(_construct(expr))


def _construct(expr: sympy.Basic) -> str:
    """The name of a SymPy construct that the language lacks, as the output reports it."""
    if expr is sympy.I or (isinstance(expr, sympy.Number) and not expr.is_real):
        return result.COMPLEX_NUMBER
    if expr is sympy.nan:
        return "nan"
    if expr is sympy.zoo:
        return "complex infinity"
    if isinstance(expr, sympy.NumberSymbol):
        return str(expr)
    return expr.func.__name__ if isinstance(expr, sympy.Function) else type(expr).__name__


def sympy_to_expression(expr: sympy.Basic, names: AbstractSet[str] = frozenset()) -> Result:
    """
    The SymPy expression ``expr`` as a result: an expression of the language, or ``NotRepresentable`` naming
    the first construct the language cannot write (a float, a complex number, ``polylog``, ``Piecewise``, …).
    ``names`` are the program's names (variables and parameters): ``pi`` is not representable where one of them is
    ``pi``.
    """
    try:
        return _to_expression(expr, names)
    except result.Unrepresentable as error:
        statement = result.unrepresentable_with(error.construct, nan=bool(expr.has(sympy.nan)),
                                                complex_infinity=bool(expr.has(sympy.zoo)),
                                                infinite=bool(expr.has(sympy.oo, -sympy.oo)))
    return result.in_real_form(statement, lambda: _real_result(expr, names))


REAL_FORM_SECONDS = 30.0
"""A guard on SymPy's proof that the imaginary part of a value is 0 (the proof takes a fraction of a second on the
values of Poisson modulo n); a value whose proof runs out of time stays not representable."""


def real_form(expr: sympy.Expr) -> Optional[sympy.Expr]:
    """
    The real part of ``expr`` written without the imaginary unit (``exp(I*a)`` as ``cos(a) + I*sin(a)``, roots of
    unity by their cosines and sines), if its imaginary part is proven 0 with its symbols real (the variables and
    parameters of a generating function are real); otherwise None. Exact: ``expand_complex`` splits the value, the
    imaginary part counts as 0 only if field operations and ``cos(t)**2 + sin(t)**2 = 1`` turn it into a literal 0
    (:func:`_pythagorean_fraction`), and the real part is shortened by the same identities.
    """
    real_symbols = {s: sympy.Dummy(s.name, real=True) for s in expr.free_symbols
                    if isinstance(s, sympy.Symbol) and not s.is_real}
    try:
        with time_limit(REAL_FORM_SECONDS):
            real, imaginary = sympy.expand_complex(expr.xreplace(real_symbols)).as_real_imag()
            if sympy.expand(imaginary) != 0 and _pythagorean_fraction(imaginary)[0] != 0:
                return None
            real = min([real, _shorter(real)], key=sympy.count_ops)
    except (TimeLimitReached, TypeError, ValueError, NotImplementedError):
        return None
    return real.xreplace({dummy: symbol for symbol, dummy in real_symbols.items()})


def _common_angles(value: sympy.Expr) -> Tuple[sympy.Expr, Dict[sympy.Expr, sympy.Expr]]:
    """
    ``value`` with the angles of its ``cos`` and ``sin`` that are rational multiples of each other written as integer
    multiples ``k*B`` of one new symbol ``B`` per class (``cos(sqrt(3))`` and ``sin(sqrt(3)/2)`` become ``cos(2*B)``
    and ``sin(B)``), so that ``expand_trig`` writes them all with ``cos(B)`` and ``sin(B)``; and the map back to the
    angles.
    """
    classes: List[List[sympy.Expr]] = []
    for angle in sorted({f.args[0] for f in value.atoms(sympy.sin, sympy.cos)}, key=sympy.default_sort_key):
        for angles in classes:
            if (angle / angles[0]).is_Rational:
                angles.append(angle)
                break
        else:
            classes.append([angle])
    forward: Dict[sympy.Expr, sympy.Expr] = {}
    back: Dict[sympy.Expr, sympy.Expr] = {}
    for angles in classes:
        ratios = [sympy.Rational(angle / angles[0]) for angle in angles]
        denominator = sympy.ilcm(*[ratio.q for ratio in ratios]) if len(ratios) > 1 else ratios[0].q
        base = sympy.Dummy("B")
        back[base] = angles[0] / denominator
        for angle, ratio in zip(angles, ratios):
            forward[sympy.cos(angle)] = sympy.cos(ratio * denominator * base)
            forward[sympy.sin(angle)] = sympy.sin(ratio * denominator * base)
    return value.xreplace(forward), back


def _without_even_sines(polynomial: sympy.Expr) -> sympy.Expr:
    """The expanded ``polynomial`` with ``sin(t)**2`` replaced by ``1 - cos(t)**2`` (a normal form modulo
    ``cos(t)**2 + sin(t)**2 = 1``, which holds for every complex ``t``)."""
    return sympy.expand(sympy.expand(polynomial).replace(
        lambda e: e.is_Pow and isinstance(e.base, sympy.sin) and e.exp.is_Integer and e.exp >= 2,
        lambda e: (1 - sympy.cos(e.base.args[0]) ** 2) ** (e.exp // 2) * e.base ** (e.exp % 2)))


def _pythagorean_fraction(value: sympy.Expr) -> Tuple[sympy.Expr, sympy.Expr, Dict[sympy.Expr, sympy.Expr]]:
    """``value`` as numerator and denominator in the normal form of :func:`_without_even_sines`, after
    :func:`_common_angles` and ``expand_trig``; the numerator is 0 if ``value`` is 0 by field operations and
    ``cos**2 + sin**2 = 1``. With the map back to the angles."""
    common, back = _common_angles(sympy.expand_trig(value))
    numerator, denominator = sympy.fraction(sympy.together(sympy.expand_trig(common)))
    return _without_even_sines(numerator), _without_even_sines(denominator), back


def _shorter(real: sympy.Expr) -> sympy.Expr:
    """The real part with the denominators ``a**2 + b**2`` of ``as_real_imag`` combined by the identities of
    :func:`_pythagorean_fraction`; written out, they make it tens of times longer."""
    numerator, denominator, back = _pythagorean_fraction(real)
    # common factors only (factor_terms): a gcd of the polynomials in exp, cos and sin takes seconds
    return (sympy.factor_terms(numerator) / sympy.factor_terms(denominator)).xreplace(back)


def _real_result(expr: sympy.Expr, names: AbstractSet[str]) -> Optional[Result]:
    """The result of the real form of ``expr``; None if there is none or the language cannot write it either."""
    real = real_form(expr)
    if real is None:
        return None
    try:
        return _to_expression(real, names)
    except result.Unrepresentable:
        return None
