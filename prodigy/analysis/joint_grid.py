"""
-----------------------------------------
Coefficient grids of joint distributions
-----------------------------------------

:func:`joint_grid` lists the exact probabilities Pr[x = i, y = j] of two variables for a window
``i in [x_from, x_to]``, ``j in [y_from, y_to]``; the other variables are marginalised by the
engine. The GUI draws them as a heatmap and a 3D view (``POST /api/jobs/<id>/joint``).

The coefficients are Taylor coefficients of the marginal generating function
(:func:`prodigy.distribution.coefficient_stream.taylor_stream`): for a rational function they come
from the exact recursion of :mod:`prodigy.distribution.rational_series`, first in x (the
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

from typing import TYPE_CHECKING, Any, Dict, Iterator, List, Mapping, Optional, Sequence, Tuple, TypeVar

import sympy

from prodigy.analysis.loops.api import Bound
from prodigy.analysis.values import exact_and_float, sym, tidy, to_sympy, upper_with_source
from prodigy.analysis.streaming import Batcher, Sink
from prodigy.distribution.coefficient_stream import Waiting, taylor_window

if TYPE_CHECKING:  # pragma: no cover
    from prodigy.distribution import Distribution

MAX_AXIS = 50
"""At most this many values per axis."""
MAX_VALUE = 1000
"""The largest value a window may reach (the expansion always starts at 0)."""
DEFAULT_AXIS = 16
"""Values per axis of the default window of an infinite distribution."""


class GridError(ValueError):
    """The grid cannot be computed for this request (unknown variable, window too large, ...)."""


def check_window(window: Any, name: str) -> Optional[Tuple[int, int]]:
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
    return low, high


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


def _default_window(support: Optional[Sequence[int]]) -> Tuple[int, int]:
    if support is None:
        return 0, DEFAULT_AXIS - 1
    low, high = support
    return low, min(high, low + MAX_AXIS - 1)


# Two windows and two symbols describe one rectangle of coefficients; the locals are its expansion state.
# pylint: disable-next=too-many-arguments,too-many-locals
def _cells_by_total_degree(expr: sympy.Expr, x: sympy.Symbol, y: sympy.Symbol, x_window: Tuple[int, int],
                           y_window: Tuple[int, int], *, incremental: bool,
                           on_wait: Waiting = None) -> Iterator[Tuple[int, int, sympy.Expr]]:
    """
    The coefficients of x^i y^j of ``expr`` in the windows as ``(r, c, coefficient)`` with ``i = x_low + c``
    and ``j = y_low + r``, by growing total degree ``r + c`` (the heatmap grows from its corner, #405): the
    coefficients of x^i are expanded once, lazily (:func:`taylor_window`), and each of them is expanded in y as
    far as the diagonal needs it.
    """
    (x_low, x_high), (y_low, y_high) = x_window, y_window
    cols, rows = x_high - x_low + 1, y_high - y_low + 1
    in_x = taylor_window(expr, x, y, x_window, y_window, incremental=incremental, on_wait=on_wait)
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


def _cell(prob: sympy.Expr, kind: str, residual: sympy.Expr, upper: Optional[sympy.Expr] = None) -> Dict[str, Any]:
    exact, number = exact_and_float(tidy(prob))
    cell: Dict[str, Any] = {"prob": exact, "p": number}
    if kind == Bound.LOWER and residual != 0:
        end, source = upper_with_source(prob, residual, upper)
        upper_exact, upper_float = exact_and_float(tidy(end))
        cell.update({"upper": upper_exact, "upper_p": upper_float, "upper_source": source})
    return cell


def _upper_cells(upper: Optional["Distribution"], x: str, y: str, x_window: Tuple[int, int],
                 y_window: Tuple[int, int]) -> Dict[Tuple[int, int], sympy.Expr]:
    """The coefficients ``(r, c) -> U[x = x_low + c, y = y_low + r]`` of a proven upper bound U in the windows,
    or none if they cannot be computed (the upper ends then come from the residual mass)."""
    if upper is None:
        return {}
    try:
        expr = to_sympy(upper.marginal(x, y))
        if expr is None:
            return {}
        sx = next((s for s in expr.free_symbols if s.name == x), sympy.Symbol(x))
        sy = next((s for s in expr.free_symbols if s.name == y), sympy.Symbol(y))
        return {(r, c): prob for r, c, prob in _cells_by_total_degree(expr, sx, sy, x_window, y_window,
                                                                     incremental=False)}
    except Exception:  # pylint: disable=broad-except  # the upper ends are only an addition
        return {}


GRID_HEADER = ("x", "y", "variables", "finite_support", "support", "mass", "mass_float")
"""The fields of a grid that do not depend on its window (:func:`grid_from_known`)."""


# Keyword-only options of the GUI's heatmap request, each with a default.
# pylint: disable-next=too-many-arguments
def joint_grid(dist: "Distribution", x: str, y: str, *, x_window: Optional[Tuple[int, int]] = None,
               y_window: Optional[Tuple[int, int]] = None, kind: str = Bound.EXACT,
               residual: Any = 0, stream: Optional[Sink] = None,
               upper: Optional["Distribution"] = None,
               known: Optional[Mapping[Tuple[int, int], Dict[str, Any]]] = None) -> Dict[str, Any]:
    """
    The exact coefficients Pr[x = i, y = j] of ``dist`` for the windows (default: the support of a
    finite distribution, else the first :data:`DEFAULT_AXIS` values), as JSON. ``cells[r][c]`` is
    the cell of ``y = y_values[r]`` and ``x = x_values[c]``. With ``stream``, the cells also go there in
    batches by growing total degree while they are computed (:mod:`prodigy.analysis.streaming`). ``upper`` is a
    proven upper bound on the exact distribution, if one is known (see the module documentation). ``known``
    maps ``(i, j)`` to the cell of ``x = i, y = j`` computed before for the same arguments; it is taken as it is.
    """
    # pylint: disable=too-many-locals
    variables = sorted(dist.get_variables())
    for name in (x, y):
        if name not in variables:
            raise GridError(f"{name!r} is not a variable of the distribution ({', '.join(variables)}).")
    if x == y:
        raise GridError("Choose two different variables.")
    marginal = dist.marginal(x, y)
    expr = to_sympy(marginal)
    if expr is None:
        raise GridError("The generating function of the marginal cannot be read.")
    sx = next((s for s in expr.free_symbols if s.name == x), sympy.Symbol(x))
    sy = next((s for s in expr.free_symbols if s.name == y), sympy.Symbol(y))
    finite = bool(marginal.is_finite())
    support = _support(expr, sx, sy) if finite else None
    x_low, x_high = x_window or _default_window(support[x] if support else None)
    y_low, y_high = y_window or _default_window(support[y] if support else None)
    check_window([x_low, x_high], x)
    check_window([y_low, y_high], y)

    residual_expr = sym(residual) if residual is not None else sympy.Integer(0)
    known = known or {}
    bounds = _upper_cells(upper if kind == Bound.LOWER and residual_expr != 0 else None, x, y,
                          (x_low, x_high), (y_low, y_high))
    x_values, y_values = list(range(x_low, x_high + 1)), list(range(y_low, y_high + 1))
    batcher = None
    if stream is not None:
        residual_exact, residual_float = exact_and_float(tidy(residual_expr) if kind == Bound.LOWER else None)
        batcher = Batcher(stream, "cells", {"kind": "grid"})
        stream({"kind": "grid", "cells": [], "header": {
            "x": x, "y": y, "variables": variables, "x_values": x_values, "y_values": y_values,
            "finite_support": finite, "support": support, "bound": kind, "residual_mass": residual_exact,
            "residual_mass_float": residual_float}})
    rows: List[List[Optional[Dict[str, Any]]]] = [[None] * len(x_values) for _ in y_values]
    shown = sympy.Integer(0)
    for r, c, prob in _cells_by_total_degree(expr, sx, sy, (x_low, x_high), (y_low, y_high),
                                             incremental=stream is not None,
                                             on_wait=None if batcher is None else batcher.flush):
        shown += prob
        rows[r][c] = known.get((x_values[c], y_values[r])) or _cell(prob, kind, residual_expr, bounds.get((r, c)))
        if batcher is not None:
            batcher.add([r, c, rows[r][c]])
    if batcher is not None:
        batcher.flush()

    mass = sym(marginal.get_probability_mass())
    mass_exact, mass_float = exact_and_float(tidy(mass))
    header = {"x": x, "y": y, "variables": variables, "finite_support": finite, "support": support,
              "mass": mass_exact, "mass_float": mass_float}
    return _grid_json(header, mass, x_values, y_values, rows, shown, kind, residual_expr)


# The windows and the cached cells of one grid request; the bound options are keyword-only.
# pylint: disable-next=too-many-arguments
def grid_from_known(header: Mapping[str, Any], x_window: Tuple[int, int], y_window: Tuple[int, int],
                    known: Mapping[Tuple[int, int], Dict[str, Any]], *, kind: str = Bound.EXACT,
                    residual: Any = 0) -> Optional[Dict[str, Any]]:
    """
    The grid of a window whose cells are all ``known`` (see :func:`joint_grid`), without the distribution:
    ``header`` holds the fields :data:`GRID_HEADER` of a grid of the same arguments, which do not depend on
    the window, and the shown mass is the sum of the exact values of the cells. None if a cell is missing or
    a value cannot be read back; then the window is computed with :func:`joint_grid`.
    """
    x_values, y_values = list(range(x_window[0], x_window[1] + 1)), list(range(y_window[0], y_window[1] + 1))
    if any(name not in header for name in GRID_HEADER) or any((i, j) not in known for i in x_values for j in y_values):
        return None
    rows: List[List[Optional[Dict[str, Any]]]] = [[known[(i, j)] for i in x_values] for j in y_values]
    try:
        shown = sympy.Add(*(sym(cell["prob"]) for row in rows for cell in row if cell is not None))
        mass = sym(header["mass"])
    except Exception:  # pylint: disable=broad-except  # computing the window is always possible
        return None
    residual_expr = sym(residual) if residual is not None else sympy.Integer(0)
    return _grid_json(header, mass, x_values, y_values, rows, shown, kind, residual_expr)


def _grid_json(header: Mapping[str, Any], mass: sympy.Expr, x_values: List[int], y_values: List[int],
               rows: List[List[Optional[Dict[str, Any]]]], shown: sympy.Expr, kind: str,
               residual: sympy.Expr) -> Dict[str, Any]:
    """The JSON of a grid: the window-independent ``header`` (:data:`GRID_HEADER`), the cells and the masses."""
    # pylint: disable=too-many-arguments,too-many-positional-arguments
    shown_exact, shown_float = exact_and_float(tidy(shown))
    outside_exact, outside_float = exact_and_float(tidy(mass - shown))
    residual_exact, residual_float = exact_and_float(tidy(residual))
    return {
        "x": header["x"],
        "y": header["y"],
        "variables": header["variables"],
        "x_values": x_values,
        "y_values": y_values,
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
