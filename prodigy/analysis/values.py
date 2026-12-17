"""
-------------------------------
Values of the analysis results
-------------------------------

The spelling of values (closed forms, numbers, tables of coefficients) and the values of queries
(:class:`QueryResult`, intervals with their guarantee). Used while the analysis runs (query handler,
step trace, nested inference) and when :mod:`prodigy.analysis.result` assembles the result; imports
only the vocabulary of the analysis, the distributions and the language.
"""
from __future__ import annotations

import logging
import itertools
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Callable, Dict, Iterable, Iterator, List, Literal, Optional, Tuple, TypeVar

import sympy
from prodigy.language import (Binop, BinopExpr, BoolType, Expr, ExprClass, NatLitExpr, NatType, Program, RealLitExpr,
                              UnopExpr, VarExpr)
from prodigy.language.engine_text import to_engine_text
from prodigy.language.normal_form import UndefinedValue, is_zero, normal_form, subexpressions
from prodigy.language.numeric import approximate, compare, is_infinity
from prodigy.language.ppy_parser import parse_ppy_expr

from prodigy.analysis.loops.api import Bound, Guarantee
from prodigy.analysis.streaming import Batcher, Sink
from prodigy.distribution.engine_text import engine_text, parse_value
from prodigy.distribution.gf.coefficient_stream import marginal_stream
from prodigy.distribution.printing import (Printed, ResultLike, as_result, canonical_result, print_distribution,
                                           print_result)
from prodigy.distribution.result import NOT_REPRESENTABLE, NotRepresentable, Result, chain
from prodigy.util.logger import log_setup

if TYPE_CHECKING:  # pragma: no cover
    from prodigy.analysis.context import AnalysisContext
    from prodigy.distribution import Distribution

T = TypeVar("T")

logger = log_setup(str(__name__).rsplit(".", maxsplit=1)[-1], logging.DEBUG)

UpperSource = Literal["certificate", "residual"]
"""Where the upper end of an interval comes from: a loop's upper certificate, or the residual mass."""

CERTIFICATE: UpperSource = "certificate"
RESIDUAL: UpperSource = "residual"



def error_type(exc: BaseException) -> str:
    """
    The `type` of an error in the result: the class name, except that every subclass of
    NotImplementedError (e.g. `ComparisonNotImplemented`) is reported as `NotImplementedError`,
    the type consumers of the result check for; the reason is in the message.
    """
    return "NotImplementedError" if isinstance(exc, NotImplementedError) else type(exc).__name__


def sym(value: Any) -> sympy.Expr:
    """
    A value as SymPy, for the analysis' own SymPy computations (the loop rules and their residual masses, which
    compute in SymPy on both engines); never used for the output, which prints results from the AST
    (:mod:`prodigy.distribution.printing`). A result is read through its engine text.
    """
    if isinstance(value, NotRepresentable):
        raise ValueError(str(value))
    if isinstance(value, ExprClass):
        value = to_engine_text(value.cast())
    return parse_value(value)


def as_value(value: ResultLike) -> Optional[Result]:
    """``value`` as a result (:func:`~prodigy.distribution.printing.as_result`); text the engine cannot read is
    not representable."""
    try:
        return as_result(value)
    except (ValueError, TypeError, SyntaxError) as error:
        return NotRepresentable(f"unreadable value ({error})")


def read_printed(text: Optional[str]) -> Optional[Result]:
    """A printed result (``.ppy`` text, :func:`exact_and_float`) read back with the ``.ppy`` parser; None if there
    is none or it is not an expression (e.g. "not representable …")."""
    if text is None or text.startswith(NOT_REPRESENTABLE):
        return None
    try:
        return parse_ppy_expr(text)
    except Exception:  # pylint: disable=broad-except  # the caller computes the value instead
        return None


def _arithmetic(operator: Binop, operands: Iterable[Result]) -> Result:
    """``operands`` joined by ``operator``, in normal form; not representable if an operand is, ``nan`` if the
    value is undefined (``∞ - ∞``, see :class:`~prodigy.language.normal_form.UndefinedValue`)."""
    terms: List[Expr] = []
    for value in operands:
        if isinstance(value, NotRepresentable):
            return value
        terms.append(value)
    try:
        return normal_form(chain(operator, terms))
    except UndefinedValue:
        return NotRepresentable("nan")
    except ZeroDivisionError:
        return NotRepresentable("division by 0")


def total(values: Iterable[Result]) -> Result:
    """The sum of ``values`` in normal form (``0`` for none; not representable if one is)."""
    return _arithmetic(Binop.PLUS, values)


def difference(left: Result, right: Result) -> Result:
    """``left - right`` in normal form (not representable if one is)."""
    return _arithmetic(Binop.MINUS, (left, right))


def product(left: Result, right: Result) -> Result:
    """``left * right`` in normal form (not representable if one is)."""
    return _arithmetic(Binop.TIMES, (left, right))


def quotient(left: Result, right: Result) -> Result:
    """``left / right`` in normal form (not representable if one is, or if ``right`` is the number 0)."""
    return _arithmetic(Binop.DIVIDE, (left, right))


def provably_equal(left: Result, right: Result) -> bool:
    """Whether ``left`` and ``right`` are provably equal: their difference is 0 in normal form, or in the canonical
    form of the engine of the analysis (False: not shown)."""
    diff = difference(left, right)
    if isinstance(diff, NotRepresentable):
        return False
    if is_zero(diff):
        return True
    canonical = canonical_result(diff)
    return isinstance(canonical, ExprClass) and is_zero(canonical)


def less(left: ResultLike, right: ResultLike) -> Optional[bool]:
    """Whether ``left < right`` (None: undecided, e.g. with parameters, or not representable)."""
    first, second = as_value(left), as_value(right)
    if first is None or second is None or isinstance(first, NotRepresentable) \
            or isinstance(second, NotRepresentable):
        return None
    order = compare(first, second)
    return None if order is None else order < 0


def exact_and_float(value: ResultLike) -> Tuple[Optional[str], Optional[float]]:
    """The printed result (:func:`~prodigy.distribution.printing.print_result`) and its floating-point
    approximation."""
    if value is None:
        return None, None
    printed = print_result(as_value(value))
    return printed.text, printed.approx


@dataclass(frozen=True)
class ExactFloat:
    """A value in the JSON of a result: its text in the language and a float, either ``None`` if unknown. The
    float is an approximation that is asked for; the text is exact (or says that the language cannot write it)."""

    exact: Optional[str] = None
    approx: Optional[float] = None
    result: Optional[Result] = field(default=None, compare=False, repr=False)
    """The result itself, for the checks of the finished result (not part of the JSON)."""

    @staticmethod
    def of(value: ResultLike) -> "ExactFloat":
        """The printed result and the float of ``value`` (:func:`exact_and_float`)."""
        result = as_value(value) if value is not None else None
        return ExactFloat(*exact_and_float(result), result=result)

    def json(self, key: str) -> Dict[str, Any]:
        """The two JSON fields ``key`` and ``key_float``."""
        return {key: self.exact, f"{key}_float": self.approx}


def is_non_finite(value: ResultLike, *, infinity: bool = False) -> bool:
    """Whether ``value`` is undefined (``nan``, complex infinity) or contains ``∞``; ``infinity=True`` accepts a
    value that is exactly ``∞``. Printed text is read as a result; text that says the value is not representable
    counts as undefined only for the undefined constructs."""
    if value is None:
        return False
    if isinstance(value, str) and value.startswith(NOT_REPRESENTABLE):
        return NotRepresentable(value[len(NOT_REPRESENTABLE) + 2:]).undefined
    result = as_value(value)
    if result is None:
        return False
    if isinstance(result, NotRepresentable):
        return result.undefined
    if infinity and is_infinity(result):
        return False
    return any(isinstance(node, RealLitExpr) and node.is_infinite() for node in subexpressions(result))


def upper_end(prob: ResultLike, residual: ResultLike) -> Result:
    """The upper end of the interval of a coefficient of a lower bound: ``min(1, prob + residual)``; the cap
    applies where the sum is provably above 1 (with parameters the sum is kept)."""
    upper = total([_known(prob), _known(residual)])
    if not isinstance(upper, NotRepresentable) and compare(upper, NatLitExpr(1)) == 1:
        return NatLitExpr(1)
    return upper


def _known(value: ResultLike) -> Result:
    result = as_value(value)
    return NotRepresentable("unknown value") if result is None else result


def upper_with_source(prob: ResultLike, residual: ResultLike, upper: ResultLike = None) -> Tuple[Result, UpperSource]:
    """The upper end of the interval of a coefficient (or event) of a lower bound ``prob`` with residual mass
    ``residual``, and where it comes from: ``min(U, prob + residual, 1)``, where ``upper`` is the value U of a
    proven upper bound (:mod:`prodigy.analysis.upper_track`) or ``None``. All three are proven upper bounds of
    the exact value. U is taken only where it is a finite number that is provably below ``prob + residual``
    (capped at 1) and provably not below ``prob`` (which would contradict the bounds: then neither is trusted to
    be tighter, and the residual end is kept)."""
    fallback = upper_end(prob, residual)
    value = as_value(upper)
    if value is None or isinstance(value, NotRepresentable) or isinstance(fallback, NotRepresentable):
        return fallback, RESIDUAL
    low = _known(prob)
    if isinstance(low, NotRepresentable) or approximate(value) is None:
        return fallback, RESIDUAL
    below_lower = compare(value, low)
    if compare(value, fallback) == -1 and below_lower in (0, 1):
        return value, CERTIFICATE
    if below_lower == -1:
        logger.warning("An upper bound %s lies below the lower bound %s; it is not used.",
                       print_result(value).text, print_result(low).text)
    return fallback, RESIDUAL


def _row(value: int, prob: Result, guarantee: Guarantee, upper: Optional[Result] = None) -> Dict[str, Any]:
    exact, number = exact_and_float(prob)
    row: Dict[str, Any] = {"value": value, "prob": exact, "p": number}
    if guarantee.kind == Bound.LOWER and guarantee.residual is not None:
        end, source = upper_with_source(prob, guarantee.residual, upper)
        upper_exact, upper_float = exact_and_float(end)
        row.update({"upper": upper_exact, "upper_p": upper_float, "upper_source": source})
    return row

MAX_UPPER_VALUE = 2000
"""The largest value of a variable whose coefficient in a marginal of the upper track is computed; beyond it the
upper ends come from the residual mass."""


def coefficient_result(marginal: "Distribution", coefficient: Any) -> Result:
    """A coefficient of a stream (:func:`~prodigy.distribution.gf.coefficient_stream.marginal_stream`: engine
    text, or a SymPy expression of the shared expansion) as a result, read by the engine of ``marginal``."""
    if isinstance(coefficient, NotRepresentable):
        return coefficient
    if isinstance(coefficient, ExprClass):
        return coefficient.cast()
    return marginal.read_result(engine_text(coefficient))


class UpperCoefficients:
    """The coefficients of the marginal of one variable of a proven upper bound (:mod:`prodigy.analysis.upper_track`),
    computed on demand by series expansion. A coefficient that cannot be computed is ``None``: its cell falls back
    to the residual mass."""

    def __init__(self, upper: Optional["Distribution"], variable: str, size: int):
        self._values: List[Result] = []
        self._stream: Optional[Iterator[Any]] = None
        self._marginal: Optional["Distribution"] = None
        if upper is None or size <= 0:
            return
        try:
            self._marginal = upper.marginal(variable)
            self._stream = marginal_stream(self._marginal, variable, min(size, MAX_UPPER_VALUE + 1),
                                           incremental=False)
        except Exception:  # pylint: disable=broad-except  # the upper ends are only an addition
            logger.debug("No coefficients of the upper bound for %s", variable, exc_info=True)

    def get(self, value: int) -> Optional[Result]:
        """The coefficient of ``variable = value``, or ``None``."""
        while self._stream is not None and self._marginal is not None and len(self._values) <= value:
            try:
                self._values.append(coefficient_result(self._marginal, next(self._stream)))
            except StopIteration:
                self._stream = None
            except Exception:  # pylint: disable=broad-except  # the upper ends are only an addition
                logger.debug("A coefficient of the upper bound failed", exc_info=True)
                self._stream = None
        return self._values[value] if 0 <= value < len(self._values) else None


@dataclass(frozen=True)
class TableSize:
    """How many rows a marginal table lists: the first ``coefficients`` values of an infinite marginal, and up
    to ``finite_terms`` states of a finite one (which is otherwise listed completely)."""

    coefficients: int
    finite_terms: int = 2000


def univariate_table(dist: "Distribution", variable: str, size: "TableSize | int", *,
                     guarantee: Guarantee = Guarantee(), stream: Optional[Batcher] = None) -> Dict[str, Any]:
    """The rows of the marginal of ``variable`` (``size``: a :class:`TableSize`, or the number of coefficients).

    Finite marginals are listed completely (up to ``size.finite_terms`` states);
    infinite ones by series expansion around 0 (:func:`~prodigy.distribution.gf.coefficient_stream.marginal_stream`).
    With ``stream``, each row also goes to the batcher as soon as it is computed (#405); the rows are the
    same. For a lower bound, each row has an upper end (:func:`upper_with_source`), also from
    ``guarantee.upper``, a proven upper bound on the exact distribution, if given."""
    size = size if isinstance(size, TableSize) else TableSize(size)
    marginal = dist.marginal(variable)
    mass = _safe(marginal.mass)
    finite = bool(_safe(marginal.has_finite_support))
    if finite:
        rows, values, truncated = _finite_rows(marginal, variable, size.finite_terms, guarantee)
        if stream is not None:
            for row in rows:
                stream.add(row)
    else:
        rows, values = _series_rows(marginal, variable, size.coefficients, guarantee, stream)
        truncated = True
    shown = total(values)
    tail = None if mass is None else difference(mass, shown)
    return {
        "variable": variable,
        "finite_support": finite,
        "rows": rows,
        "truncated": truncated,
        **ExactFloat.of(mass).json("mass"),
        **ExactFloat.of(shown).json("shown_mass"),
        **ExactFloat.of(tail).json("tail_mass"),
    }


def _upper_coefficients(guarantee: Guarantee, variable: str, size: int) -> UpperCoefficients:
    """The coefficients of the proven upper bound of a lower bound, if there is one (else none)."""
    upper = guarantee.upper if guarantee.kind == Bound.LOWER else None
    return UpperCoefficients(upper, variable, size)


def _finite_rows(marginal: "Distribution", variable: str, max_terms: int,
                 guarantee: Guarantee) -> Tuple[List[Dict[str, Any]], List[Result], bool]:
    """The rows of a finite marginal, sorted by value, their probabilities, and whether more than ``max_terms``
    states were cut."""
    terms = list(itertools.islice(marginal.terms(), max_terms + 1))
    pairs = sorted(((state[variable], prob) for prob, state in terms[:max_terms]
                    if isinstance(prob, NotRepresentable) or not is_zero(prob)), key=lambda pair: pair[0])
    bounds = _upper_coefficients(guarantee, variable, max((int(value) for value, _ in pairs), default=-1) + 1)
    rows = [_row(value, prob, guarantee, bounds.get(int(value))) for value, prob in pairs]
    return rows, [prob for _, prob in pairs], len(terms) > max_terms


def _series_rows(marginal: "Distribution", variable: str, limit: int, guarantee: Guarantee,
                 stream: Optional[Batcher]) -> Tuple[List[Dict[str, Any]], List[Result]]:
    """The first ``limit`` rows of an infinite marginal by series expansion, and their probabilities; each row also
    goes to ``stream``."""
    coefficients = marginal_stream(marginal, variable, limit, incremental=stream is not None,
                                   on_wait=None if stream is None else stream.flush)
    bounds = _upper_coefficients(guarantee, variable, limit)
    rows, values = [], []
    for value, coefficient in enumerate(coefficients):
        prob = coefficient_result(marginal, coefficient)
        row = _row(value, prob, guarantee, bounds.get(value))
        rows.append(row)
        values.append(prob)
        if stream is not None:
            stream.add(row)
    return rows, values


def joint_table(dist: "Distribution", limit: int) -> Optional[Dict[str, Any]]:
    """All states of a finite distribution, sorted, if there are at most ``limit`` of them."""
    if not _safe(dist.has_finite_support):
        return None
    terms = list(itertools.islice(dist.terms(), limit + 1))
    if len(terms) > limit:
        return {"variables": sorted(dist.get_variables()), "rows": [], "truncated": True}
    variables = sorted(dist.get_variables())
    rows: List[Dict[str, Any]] = []
    for prob, state in terms:
        if not isinstance(prob, NotRepresentable) and is_zero(prob):
            continue
        exact, number = exact_and_float(prob)
        rows.append({"state": {v: state[v] for v in variables if v in state.valuations},
                     "prob": exact, "p": number})
    rows.sort(key=lambda r: tuple(r["state"].get(v, 0) for v in variables))
    return {"variables": variables, "rows": rows, "truncated": False}


@dataclass
class Interval:
    """The proven interval of a query value and how it was obtained."""

    lower: ExactFloat = ExactFloat()
    upper: ExactFloat = ExactFloat()
    upper_source: Optional[UpperSource] = None
    """For a lower bound with an upper end: whether it comes from a certificate or the residual mass."""
    bound: str = Bound.EXACT
    note: str = ""


@dataclass
class QueryPosition:
    """Where a query is: its number among the program's queries and its line and column in the source."""

    index: int = 0
    line: Optional[int] = None
    column: Optional[int] = None


@dataclass
class QueryResult:
    """The answer to one query of the program (``?Pr``, ``?Ex``, ``!Print``, ...)."""

    kind: str
    """``probability``, ``marginal``, ``expectation``, ``variance``, ``covariance``, ``print``, ``plot`` or
    ``optimization``."""
    expr: Optional[str]
    value: ExactFloat = ExactFloat()
    interval: Interval = field(default_factory=Interval)
    data: Dict[str, Any] = field(default_factory=dict)
    position: QueryPosition = field(default_factory=QueryPosition)
    error: Optional[Dict[str, str]] = None
    """``{"type", "message"}`` of a query that could not be computed, else None."""

    def to_json(self) -> Dict[str, Any]:
        interval = self.interval
        return {
            "index": self.position.index,
            "kind": self.kind,
            "expr": self.expr,
            **self.value.json("value"),
            **interval.lower.json("lower"),
            **interval.upper.json("upper"),
            "upper_source": interval.upper_source,
            "bound": interval.bound,
            "note": interval.note,
            "line": self.position.line,
            "column": self.position.column,
            "data": self.data,
            "error": self.error,
        }


def is_monotone_nonnegative(expr: Expr, program: Optional[Program] = None) -> bool:
    """True if E[expr] can only grow when probability mass is added, i.e. ``expr`` is
    built from natural/boolean variables and non-negative literals with ``+``, ``*``, ``/`` (by a
    positive literal) and ``^`` (by a natural literal)."""
    variables = getattr(program, "variables", {}) or {}
    if isinstance(expr, VarExpr):
        typ = variables.get(expr.var)
        return typ is None or isinstance(typ, (NatType, BoolType))
    if isinstance(expr, NatLitExpr):
        return True
    if isinstance(expr, RealLitExpr):
        try:
            return expr.to_fraction() >= 0
        except Exception:  # pylint: disable=broad-except
            return False
    if isinstance(expr, BinopExpr):
        if expr.operator in (Binop.PLUS, Binop.TIMES):
            return is_monotone_nonnegative(expr.lhs, program) and \
                is_monotone_nonnegative(expr.rhs, program)
        if expr.operator == Binop.DIVIDE:
            return is_monotone_nonnegative(expr.lhs, program) and \
                isinstance(expr.rhs, (NatLitExpr, RealLitExpr)) and _positive_literal(expr.rhs)
        if expr.operator == Binop.POWER:
            return is_monotone_nonnegative(expr.lhs, program) and isinstance(expr.rhs, NatLitExpr)
    if isinstance(expr, UnopExpr):
        return False
    return False


def _positive_literal(expr: Expr) -> bool:
    if isinstance(expr, NatLitExpr):
        return expr.value > 0
    if not isinstance(expr, RealLitExpr):
        return False
    try:
        return expr.to_fraction() > 0
    except Exception:  # pylint: disable=broad-except
        return False


def make_interval(value: ResultLike, guarantee: Guarantee, *, monotone: bool,
                  probability: bool) -> Tuple[Optional[Result], Optional[Result], str, str]:
    """(lower, upper, bound, note) for a query value under ``guarantee``, see the module documentation."""
    kind, residual = guarantee.kind, guarantee.residual
    result = as_value(value)
    if kind == Bound.EXACT:
        return result, result, Bound.EXACT, ""
    if not monotone:
        return None, None, Bound.UNKNOWN, \
            "No bound: the expression is not monotone in the distribution."
    if kind == Bound.LOWER:
        residual_result = as_value(residual)
        if isinstance(residual_result, ExprClass) and is_zero(residual_result):
            return result, result, Bound.EXACT, ""
        if probability and residual_result is not None and not isinstance(residual_result, NotRepresentable):
            return result, upper_end(_known(result), residual_result), Bound.LOWER, ""
        return result, None, Bound.LOWER, \
            "Lower bound only: mass not yet accounted for may carry arbitrarily large values."
    if kind == Bound.UPPER:
        return None, result, Bound.UPPER, ""
    return None, None, Bound.UNKNOWN, "No guaranteed bound for this approximation."


Known = Tuple[ResultLike, ResultLike]
"""Bounds of a query known from elsewhere: (lower, upper), ``None`` for an unknown side."""


def tighten_interval(lower: Optional[Result], upper: Optional[Result], bound: str,
                     known: Known) -> Tuple[Optional[Result], Optional[Result], str]:
    """Intersects an interval with bounds known from elsewhere (``None``: unknown side); undecided comparisons
    keep the interval's own end."""
    if bound not in (Bound.LOWER, Bound.EXACT):
        return lower, upper, bound
    known_lower, known_upper = as_value(known[0]), as_value(known[1])
    if known_lower is not None and (lower is None or less(lower, known_lower)):
        lower = known_lower
    if known_upper is not None and (upper is None or less(known_upper, upper)):
        upper = known_upper
    if lower is not None and upper is not None and not isinstance(lower, NotRepresentable) \
            and not isinstance(upper, NotRepresentable) and compare(lower, upper) == 0:
        bound = Bound.EXACT
    return lower, upper, bound


def with_upper(known: Optional[Known], upper: ResultLike) -> Optional[Known]:
    """``known`` bounds of a query (``None``: none) with the upper bound ``upper`` added (``None``: none): both
    are proven, so the smaller one holds. Undecided comparisons keep the bound known before."""
    if upper is None:
        return known
    if known is None:
        return None, upper
    lower, before = known
    if before is None:
        return lower, upper
    return (lower, upper) if less(upper, before) else known


def finish_query(session: "AnalysisContext", query: QueryResult, value: ResultLike, *, monotone: bool,
                 known: Optional[Known] = None) -> QueryResult:
    """Fills the value and the interval of ``query`` from ``value`` and the session's bound state, intersected
    with ``known`` bounds (e.g. from the strategy of the loop right before the query, or from the upper track,
    :mod:`prodigy.analysis.upper_track`). ``upper_source`` says whether the upper end of a lower bound is one of
    them (``certificate``) or the residual end (``residual``). Only a probability query gets the upper end of
    the residual mass."""
    result = as_value(value)
    query.value = ExactFloat.of(result)
    lower, upper, bound, note = make_interval(result, Guarantee(session.bound_kind, session.residual),
                                              monotone=monotone, probability=query.kind == "probability")
    residual_upper = upper
    if known is not None and monotone:
        lower, upper, bound = tighten_interval(lower, upper, bound, known)
        if bound == Bound.LOWER and lower is not None:
            # the value of a lower-bound query is its lower end
            query.value = ExactFloat.of(lower)
        if upper is not None:
            note = ""
    interval = query.interval
    interval.lower, interval.upper, interval.bound = ExactFloat.of(lower), ExactFloat.of(upper), bound
    if bound == Bound.LOWER and upper is not None:
        interval.upper_source = RESIDUAL if residual_upper is not None and upper is residual_upper else CERTIFICATE
    if note and not interval.note:
        interval.note = note
    return query


def distribution_header(dist: "Distribution", printed: Optional[Printed] = None) -> Dict[str, Any]:
    """The JSON summary of a distribution without its tables: closed form (printed by its engine,
    :func:`~prodigy.distribution.printing.print_distribution`), variables, mass; ``marginals``, ``expectations`` and
    ``joint`` are empty (:func:`describe_distribution` fills them). ``printed`` is the closed form if it is
    printed already."""
    # in this order: the engine's results (e.g. GiNaC's term order) may depend on the order of the computations
    variables = sorted(dist.get_variables())
    parameters = sorted(dist.get_parameters())
    mass = ExactFloat.of(_safe(dist.mass))
    finite = bool(_safe(dist.has_finite_support))
    closed_form = printed if printed is not None else print_distribution(dist)
    return {
        "closed_form": closed_form.text,
        "latex": closed_form.latex,
        "variables": variables,
        "parameters": parameters,
        "finite_support": finite,
        **mass.json("mass"),
        "marginals": {},
        "expectations": {},
        "joint": None,
    }


def describe_distribution(dist: "Distribution", *, limit: int, guarantee: Guarantee = Guarantee(),
                          stream: Optional[Sink] = None, printed: Optional[Printed] = None) -> Dict[str, Any]:
    """The JSON summary of an output distribution (:func:`distribution_header`) with the tables of its marginals
    and the expectations of its variables; with ``stream``, the coefficients of the marginals also go to
    ``stream`` in batches while they are computed (:mod:`prodigy.analysis.streaming`)."""
    summary = distribution_header(dist, printed)
    variables = summary["variables"]
    if limit > 0:
        summary["marginals"] = _marginal_tables(dist, variables, limit, guarantee, stream)
        summary["joint"] = _safe(lambda: joint_table(dist, limit * 4))
    for variable in variables:
        try:
            summary["expectations"][variable] = ExactFloat.of(dist.integral(VarExpr(variable))).json("value")
        except Exception as exc:  # pylint: disable=broad-except
            summary["expectations"][variable] = {"value": None, "value_float": None, "error": str(exc)}
    return summary


def _marginal_tables(dist: "Distribution", variables: List[str], limit: int, guarantee: Guarantee,
                     stream: Optional[Sink]) -> Dict[str, Any]:
    """The table of each variable's marginal (an ``error`` entry where it fails); see
    :func:`describe_distribution`."""
    if stream is not None:
        stream({"kind": "coefficients", "event": "start", "variables": list(variables), "limit": limit,
                "bound": guarantee.kind, **_residual_json(guarantee)})
    tables: Dict[str, Any] = {}
    for variable in variables:
        batcher = None if stream is None else Batcher(stream, "rows", {"kind": "coefficients", "variable": variable})
        try:
            tables[variable] = univariate_table(dist, variable, limit, guarantee=guarantee, stream=batcher)
            if batcher is not None:
                batcher.flush(done=True, finite_support=tables[variable]["finite_support"])
        except Exception as exc:  # pylint: disable=broad-except
            tables[variable] = {"variable": variable, "error": str(exc), "rows": []}
            if batcher is not None:
                batcher.flush(done=True, error=str(exc))
    return tables


def _residual_json(guarantee: Guarantee) -> Dict[str, Any]:
    """``residual_mass`` and ``residual_mass_float`` of a guarantee: the residual of a lower bound, else None."""
    return ExactFloat.of(guarantee.lower_residual).json("residual_mass")


def bounds_explanation(kind: str, residual: Optional[str], upper: bool = False) -> str:
    if kind == Bound.EXACT:
        return "Exact: every loop was handled by a certified method or terminated during unrolling."
    if kind == Bound.LOWER:
        return ("Lower bound: the result lies coefficient-wise below the exact distribution; "
                f"at most {residual} probability mass is unaccounted for. "
                "No termination assumption is involved."
                + (" A proven upper bound per state (from a loop's certificate) tightens the upper ends."
                   if upper else ""))
    if kind == Bound.UPPER:
        return ("Upper bound: the result lies coefficient-wise above the exact distribution "
                "(by a superinvariant). It is exact if the loops terminate almost surely.")
    return ("Approximation without guaranteed direction: approximations of different kinds were "
            "combined or a side condition could not be checked.")


def _safe(function: Callable[[], T]) -> Optional[T]:
    try:
        return function()
    except Exception:  # pylint: disable=broad-except
        return None
