"""How the SymPy engine prints (#511): :class:`SympySettings`, set per analysis with
:meth:`~prodigy.distribution.gf.sympy.engine.SympyGF.configured`. ``GeneratingFunctionSettings`` is its deprecated
name until v0.8.0 (#572)."""
from __future__ import annotations

from contextvars import ContextVar
from dataclasses import dataclass

from prodigy.util.deprecation import module_getattr

__all__ = ["SympySettings"]


@dataclass(frozen=True)
class SympySettings:
    """How the SymPy engine prints; set per analysis, see :meth:`SympyGF.configured`.

    No setting changes the computation: closed forms get their numerator and denominator factored, polynomials
    are expanded (see ``_arithmetic``). Simplifying
    the shown result is a matter of display (:mod:`prodigy.distribution.display`, #404)."""

    latex_output: bool = False
    """``str()`` gives LaTeX instead of a SymPy expression."""


_SETTINGS: ContextVar[SympySettings] = ContextVar(
    "generating_function_settings", default=SympySettings())

__getattr__ = module_getattr(__name__, {"GeneratingFunctionSettings": "SympySettings"}, since="v0.7.0", until="v0.8.0")
