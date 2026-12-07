"""
Errors and helpers shared by the loop strategies.
"""
from __future__ import annotations

from typing import Any, Dict, Optional, Union

import sympy

from prodigy.analysis.exceptions import UnsupportedLoopError, VerificationError
from prodigy.distribution import Distribution

# UnsupportedLoopError is defined in prodigy.analysis.exceptions, so that loops.api can raise it
__all__ = ["UnsupportedLoopError", "InvariantRefutedError", "InvariantLike"]


class InvariantRefutedError(VerificationError):
    """
    A proposed invariant was not certified. ``details`` holds the evidence; its ``verdict`` is ``refuted``
    if the invariant is provably wrong and ``unknown`` if it could be neither proven nor refuted.
    """

    def __init__(self, message: str, details: Optional[Dict[str, Any]] = None):
        super().__init__(message)
        self.details = details or {}


def _mass(dist: Distribution) -> sympy.Expr:
    # pylint: disable=import-outside-toplevel
    from prodigy.analysis.values import sym
    return sym(dist.get_probability_mass())


# What may stand for an invariant or generating function: its text, a SymPy expression or a distribution.
InvariantLike = Union[str, sympy.Expr, Distribution]
