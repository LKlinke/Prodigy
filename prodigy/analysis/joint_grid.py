"""
-----------------------------------------
Coefficient grids of joint distributions
-----------------------------------------

:func:`joint_grid` lists the exact probabilities Pr[x = i, y = j] of two variables for a window
``i in [x_from, x_to]``, ``j in [y_from, y_to]``; the other variables are marginalised by the
engine. The GUI draws them as a heatmap and a 3D view (``POST /api/jobs/<id>/joint``).

The coefficients are Taylor coefficients of the marginal generating function
(:func:`prodigy.distribution.gf.coefficient_stream.taylor_stream`): for a rational function they come
from the exact recursion of :mod:`prodigy.distribution.gf.rules.rational_series`, first in x (the
coefficients are rational functions in y) and then in y; other functions (e.g. ``exp`` of a Poisson
distribution) are expanded with SymPy's ``series``. No value is approximated. They are computed by
growing total degree, so that a streamed grid grows from its corner (#405).

The result carries the guarantee of the analysis it comes from (``bound``): for a lower bound,
every cell is a lower bound and at most ``residual_mass`` is not accounted for (the "?" mass,
which may still end up in any cell, outside the window, or nowhere); ``outside_mass`` is the
mass of the computed distribution outside the window. With a proven upper bound U on the exact distribution
(``upper``, :mod:`prodigy.analysis.upper_track`), each cell's upper end is min(U, lower + residual, 1), and
``upper_source`` says which (:func:`~prodigy.analysis.result.upper_with_source`).

Cells computed before (``known``, kept by the web server across window changes, #469) are taken as they
are: a cell's JSON depends only on the distribution, its guarantee and the values ``(i, j)``. A window whose
cells are all known needs no distribution at all (:func:`grid_from_known`): its shown mass is the sum of their
exact values, and the rest of the grid does not depend on the window.
"""
from __future__ import annotations

from typing import (TYPE_CHECKING, Any, Callable, Dict, Iterator, List, Mapping, NamedTuple, Optional, Sequence, Tuple,
                    TypeVar)

import sympy

from prodigy.analysis.loops.api import Bound, Guarantee
from prodigy.analysis.values import (as_value, coefficient_result, difference, exact_and_float, read_printed, total,
                                     upper_with_source)
from prodigy.distribution.gf.coefficient_stream import sympy_form
from prodigy.distribution.measure import function_of
from prodigy.distribution.result import Result
from prodigy.language import ExprClass, NatLitExpr
from prodigy.language.normal_form import is_zero
from prodigy.analysis.streaming import Batcher, Sink
from prodigy.distribution.gf.coefficient_stream import Waiting, taylor_window

if TYPE_CHECKING:  # pragma: no cover
    from prodigy.distribution.measure import Measure

MAX_AXIS = 50
"""At most this many values per axis."""
MAX_VALUE = 1000
"""The largest value a window may reach (the expansion always starts at 0)."""
DEFAULT_AXIS = 16
"""Values per axis of the default window of an infinite distribution."""


class GridError(ValueError):
    """The grid cannot be computed for this request (unknown variable, window too large, ...)."""


class Window(NamedTuple):
    """The values ``low, ..., high`` of one axis."""

    low: int
    high: int

    @property
    def values(self) -> List[int]:
        return list(range(self.low, self.high + 1))


class GridWindow(NamedTuple):
    """The window of a grid: the values of x and of y."""

    x: Window
    y: Window


class GridAxes(NamedTuple):
    """The two variables of a grid and their windows (``None``: the default window, :func:`joint_grid`)."""

    x: str
    y: str
    x_window: Optional[Sequence[int]] = None
    y_window: Optional[Sequence[int]] = None


def check_window(window: Any, name: str) -> Optional[Window]:
    """``window`` as ``(from, to)``, or None for the default window; raises :class:`GridError`."""
    if window is None:
        return None
    if (not isinstance(window, (list, tuple)) or len(window) != 2
            or any(isinstance(v, bool) or not isinstance(v, int) for v in window)):
        raise GridError(f"The window of {name} must be two whole numbers [from, to].")
    low, high = window
    if not 0 <= low <= high <= MAX_VALUE:
        raise GridError(f"The window of {name} must satisfy 0 ≤ from ≤ to ≤ {MAX_VALUE}.")
    if high - low + 1 > MAX_AXIS:
        raise GridError(f"At most {MAX_AXIS} values of {name} at once.")
    return Window(low, high)


def _support(expr: sympy.Expr, x: sympy.Symbol, y: sympy.Symbol) -> Optional[Dict[str, List[int]]]:
    """The bounding box of the exponents of a polynomial in x and y, or None."""
    try:
        poly = sympy.Poly(sympy.expand(sympy.cancel(expr)), x, y)
    except sympy.PolynomialError:
        return None
    monomials = [m for m, c in poly.terms() if c != 0]
    if not monomials:
        return None
    return {str(x): [min(m[0] for m in monomials), max(m[0] for m in monomials)],
            str(y): [min(m[1] for m in monomials), max(m[1] for m in monomials)]}


def _default_window(support: Optional[Sequence[int]]) -> Window:
    if support is None:
        return Window(0, DEFAULT_AXIS - 1)
    low, high = support
    return Window(low, min(high, low + MAX_AXIS - 1))


def _symbols(expr: sympy.Expr, x: str, y: str) -> Tuple[sympy.Symbol, sympy.Symbol]:
    """The symbols of ``x`` and ``y`` in ``expr`` (new ones if it does not contain them)."""
    return (next((s for s in expr.free_symbols if s.name == x), sympy.Symbol(x)),
            next((s for s in expr.free_symbols if s.name == y), sympy.Symbol(y)))


def _cells_by_total_degree(expr: sympy.Expr, symbols: Tuple[sympy.Symbol, sympy.Symbol], window: GridWindow, *,
                           incremental: bool, on_wait: Waiting = None) -> Iterator[Tuple[int, int, sympy.Expr]]:
    """
    The coefficients of x^i y^j of ``expr`` in the windows as ``(r, c, coefficient)`` with ``i = x_low + c``
    and ``j = y_low + r``, by growing total degree ``r + c`` (the heatmap grows from its corner, #405): the
    coefficients of x^i are expanded once, lazily (:func:`taylor_window`), and each of them is expanded in y as
    far as the diagonal needs it.
    """
    cols, rows = len(window.x.values), len(window.y.values)
    in_x = taylor_window(expr, *symbols, window.x, window.y, incremental=incremental, on_wait=on_wait)
    in_y: List[Iterator[sympy.Expr]] = []
    for degree in range(rows + cols - 1):
        if degree < cols:
            in_y.append(_next(in_x))
        for c in range(max(0, degree - rows + 1), min(cols - 1, degree) + 1):
            yield degree - c, c, _next(in_y[c])


Item = TypeVar("Item")


def _next(stream: Iterator[Item]) -> Item:
    """The next column or coefficient of :func:`taylor_window`, which yields as many as asked for."""
    for value in stream:
        return value
    raise AssertionError("the Taylor stream ended early")  # pragma: no cover - taylor_window yields the windows


def _cell(prob: Result, kind: str, residual: Result, upper: Optional[Result] = None) -> Dict[str, Any]:
    exact, number = exact_and_float(prob)
    cell: Dict[str, Any] = {"prob": exact, "p": number}
    if kind == Bound.LOWER and not _is_zero(residual):
        end, source = upper_with_source(prob, residual, upper)
        upper_exact, upper_float = exact_and_float(end)
        cell.update({"upper": upper_exact, "upper_p": upper_float, "upper_source": source})
    return cell


def _upper_cells(upper: Optional["Measure"], axes: GridAxes,
                 window: GridWindow) -> Dict[Tuple[int, int], Result]:
    """The coefficients ``(r, c) -> U[x = x_low + c, y = y_low + r]`` of a proven upper bound U in the windows,
    or none if they cannot be computed (the upper ends then come from the residual mass)."""
    if upper is None:
        return {}
    try:
        marginal = upper.marginal(axes.x, axes.y)
        expr = sympy_form(function_of(marginal, "a table of joint probabilities"))
        if expr is None:
            return {}
        return {(r, c): coefficient_result(marginal, prob)
                for r, c, prob in _cells_by_total_degree(expr, _symbols(expr, axes.x, axes.y), window,
                                                         incremental=False)}
    except Exception:  # pylint: disable=broad-except  # the upper ends are only an addition
        return {}


GRID_HEADER = ("x", "y", "variables", "finite_support", "support", "mass", "mass_float")
"""The fields of a grid that do not depend on its window (:func:`grid_from_known`)."""


def _marginal(dist: "Measure", axes: GridAxes
              ) -> Tuple["Measure", sympy.Expr, Tuple[sympy.Symbol, sympy.Symbol], Dict[str, Any]]:
    """The marginal of the two variables, its generating function, the symbols of the variables in it and the
    window-independent fields of the grid (without the mass); raises :class:`GridError`."""
    variables = sorted(dist.variables)
    for name in (axes.x, axes.y):
        if name not in variables:
            raise GridError(f"{name!r} is not a variable of the distribution ({', '.join(variables)}).")
    if axes.x == axes.y:
        raise GridError("Choose two different variables.")
    marginal = dist.marginal(axes.x, axes.y)
    expr = sympy_form(function_of(marginal, "a table of joint probabilities"))
    if expr is None:
        raise GridError("The generating function of the marginal cannot be read.")
    symbols = _symbols(expr, axes.x, axes.y)
    finite = bool(marginal.has_finite_support())
    header = {"x": axes.x, "y": axes.y, "variables": variables, "finite_support": finite,
              "support": _support(expr, *symbols) if finite else None}
    return marginal, expr, symbols, header


def _window(axes: GridAxes, support: Optional[Dict[str, List[int]]]) -> GridWindow:
    """The windows of ``axes``, or the default ones (:func:`_default_window`); raises :class:`GridError`."""
    x_window = Window(*axes.x_window) if axes.x_window else _default_window(support[axes.x] if support else None)
    y_window = Window(*axes.y_window) if axes.y_window else _default_window(support[axes.y] if support else None)
    check_window(list(x_window), axes.x)
    check_window(list(y_window), axes.y)
    return GridWindow(x_window, y_window)


def _residual(guarantee: Guarantee) -> Result:
    residual = as_value(guarantee.residual)
    return NatLitExpr(0) if residual is None else residual


def _is_zero(value: Result) -> bool:
    return isinstance(value, ExprClass) and is_zero(value)


Cells = List[List[Optional[Dict[str, Any]]]]


def _start_stream(stream: Sink, header: Mapping[str, Any], window: GridWindow, guarantee: Guarantee) -> Batcher:
    """The batcher of the streamed cells, after the header of the grid went to ``stream``."""
    kind = guarantee.kind
    residual_exact, residual_float = exact_and_float(_residual(guarantee) if kind == Bound.LOWER else None)
    batcher = Batcher(stream, "cells", {"kind": "grid"})
    stream({"kind": "grid", "cells": [], "header": {
        "x": header["x"], "y": header["y"], "variables": header["variables"], "x_values": window.x.values,
        "y_values": window.y.values, "finite_support": header["finite_support"], "support": header["support"],
        "bound": kind, "residual_mass": residual_exact, "residual_mass_float": residual_float}})
    return batcher


def _cell_maker(axes: GridAxes, window: GridWindow, guarantee: Guarantee,
                known: Mapping[Tuple[int, int], Dict[str, Any]]) -> Callable[[int, int, Result], Dict[str, Any]]:
    """The cell ``(r, c)`` with probability ``prob``: the known one or a new one, whose upper end comes from the
    upper bound of ``guarantee`` if there is one."""
    kind, residual = guarantee.kind, _residual(guarantee)
    bounds = _upper_cells(guarantee.upper if kind == Bound.LOWER and not _is_zero(residual) else None, axes, window)

    def cell(r: int, c: int, prob: Result) -> Dict[str, Any]:
        return known.get((window.x.low + c, window.y.low + r)) or _cell(prob, kind, residual, bounds.get((r, c)))
    return cell


def _cells(marginal: "Measure", expr: sympy.Expr, symbols: Tuple[sympy.Symbol, sympy.Symbol],
           window: GridWindow, cell: Callable[[int, int, Result], Dict[str, Any]], batcher: Optional[Batcher]
           ) -> Tuple[Cells, Result]:
    """The cells of the window by growing total degree (read by the engine of ``marginal``) and their exact sum;
    they also go to ``batcher``."""
    rows: Cells = [[None] * len(window.x.values) for _ in window.y.values]
    shown: List[Result] = []
    for r, c, coefficient in _cells_by_total_degree(expr, symbols, window, incremental=batcher is not None,
                                                    on_wait=None if batcher is None else batcher.flush):
        prob = coefficient_result(marginal, coefficient)
        shown.append(prob)
        rows[r][c] = cell(r, c, prob)
        if batcher is not None:
            batcher.add([r, c, rows[r][c]])
    if batcher is not None:
        batcher.flush()
    return rows, total(shown)


def joint_grid(dist: "Measure", axes: GridAxes, *, guarantee: Guarantee = Guarantee(),
               stream: Optional[Sink] = None,
               known: Optional[Mapping[Tuple[int, int], Dict[str, Any]]] = None) -> Dict[str, Any]:
    """
    The exact coefficients Pr[x = i, y = j] of ``dist`` for the windows of ``axes`` (default: the support of a
    finite distribution, else the first :data:`DEFAULT_AXIS` values), as JSON. ``cells[r][c]`` is
    the cell of ``y = y_values[r]`` and ``x = x_values[c]``. With ``stream``, the cells also go there in
    batches by growing total degree while they are computed (:mod:`prodigy.analysis.streaming`). The upper bound
    of ``guarantee`` is a proven upper bound on the exact distribution, if one is known (see the module
    documentation). ``known`` maps ``(i, j)`` to the cell of ``x = i, y = j`` computed before for the same
    arguments; it is taken as it is.
    """
    marginal, expr, symbols, header = _marginal(dist, axes)
    window = _window(axes, header["support"])
    batcher = None if stream is None else _start_stream(stream, header, window, guarantee)
    rows, shown = _cells(marginal, expr, symbols, window, _cell_maker(axes, window, guarantee, known or {}), batcher)
    mass = marginal.mass()
    header["mass"], header["mass_float"] = exact_and_float(mass)
    return _grid_json(header, window, rows, (shown, mass), guarantee)


def grid_from_known(header: Mapping[str, Any], window: GridWindow, known: Mapping[Tuple[int, int], Dict[str, Any]],
                    *, guarantee: Guarantee = Guarantee()) -> Optional[Dict[str, Any]]:
    """
    The grid of a window whose cells are all ``known`` (see :func:`joint_grid`), without the distribution:
    ``header`` holds the fields :data:`GRID_HEADER` of a grid of the same arguments, which do not depend on
    the window, and the shown mass is the sum of the exact values of the cells. None if a cell is missing or
    a value cannot be read back; then the window is computed with :func:`joint_grid`.
    """
    x_values, y_values = window.x.values, window.y.values
    if any(name not in header for name in GRID_HEADER) or any((i, j) not in known for i in x_values for j in y_values):
        return None
    rows: Cells = [[known[(i, j)] for i in x_values] for j in y_values]
    values = [read_printed(cell["prob"]) for row in rows for cell in row if cell is not None]
    mass = read_printed(header["mass"])
    if mass is None or any(value is None for value in values):
        return None  # computing the window is always possible
    shown = total(value for value in values if value is not None)
    return _grid_json(header, window, rows, (shown, mass), guarantee)


def _grid_json(header: Mapping[str, Any], window: GridWindow, rows: Cells,
               masses: Tuple[Result, Result], guarantee: Guarantee) -> Dict[str, Any]:
    """The JSON of a grid: the window-independent ``header`` (:data:`GRID_HEADER`), the cells and the masses
    ``(shown, mass)``."""
    shown, mass = masses
    kind, residual = guarantee.kind, _residual(guarantee)
    shown_exact, shown_float = exact_and_float(shown)
    outside_exact, outside_float = exact_and_float(difference(mass, shown))
    residual_exact, residual_float = exact_and_float(residual)
    return {
        "x": header["x"],
        "y": header["y"],
        "variables": header["variables"],
        "x_values": window.x.values,
        "y_values": window.y.values,
        "cells": rows,
        "finite_support": header["finite_support"],
        "support": header["support"],
        "bound": kind,
        "mass": header["mass"],
        "mass_float": header["mass_float"],
        "shown_mass": shown_exact,
        "shown_mass_float": shown_float,
        "outside_mass": outside_exact,
        "outside_mass_float": outside_float,
        "residual_mass": residual_exact if kind == Bound.LOWER else None,
        "residual_mass_float": residual_float if kind == Bound.LOWER else None,
        "limits": {"max_axis": MAX_AXIS, "max_value": MAX_VALUE},
    }
