"""Re-exports the coefficient-wise order (moved in #511) until the end of v0.7.0.

``<=`` on distributions is the obligation :func:`~prodigy.distribution.pgf.rules.obligations.leq` since rule PR 2 of
#552: ``OrderVerdict`` became :class:`~prodigy.distribution.values.Verdict` (``holds`` is ``value``, the witness a
:class:`~prodigy.distribution.values.NegativeCoefficient` with the state), and ``nonneg_verdict`` and
``coefficient_verdict`` became steps of the chain :func:`~prodigy.distribution.pgf.rules.obligations.decide_nonneg`.
"""

from prodigy.distribution.errors import UndecidedComparisonError
from prodigy.distribution.pgf.rules.obligations import Coefficient, SEARCH_COEFFICIENTS, dominates_finite

__all__ = ["Coefficient", "SEARCH_COEFFICIENTS", "UndecidedComparisonError", "dominates_finite"]
