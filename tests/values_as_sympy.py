"""Results as SymPy expressions, for the tests' own comparisons (the analysis computes no SymPy since #572, PR 10)."""
from typing import Any

import sympy

from prodigy.distribution.engine_text import parse_value
from prodigy.distribution.result import NotRepresentable
from prodigy.language import ExprClass
from prodigy.language.engine_text import to_engine_text


def sym(value: Any) -> sympy.Expr:
    """``value`` (a result, engine text or a number) as SymPy, read through its engine text."""
    if isinstance(value, NotRepresentable):
        raise ValueError(str(value))
    if isinstance(value, ExprClass):
        value = to_engine_text(value.cast())
    return parse_value(value)
