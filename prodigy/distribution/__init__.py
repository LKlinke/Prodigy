"""
Distributions: the semantic interface, the generating-function logic and the engines (#511).

* :mod:`prodigy.distribution.distribution`: the :class:`Distribution` interface and the
  :class:`CommonDistributionsFactory`; :mod:`~prodigy.distribution.values`, :mod:`~prodigy.distribution.errors`
  and :mod:`~prodigy.distribution.terms` hold the value types, errors and term helpers it uses.
* :mod:`prodigy.distribution.gf`: the logic on generating functions
  (:class:`~prodigy.distribution.gf.generating_function.GeneratingFunction`, in layers), the proof rules on closed
  forms (:mod:`prodigy.distribution.gf.rules`) and the engines
  :class:`~prodigy.distribution.gf.sympy.engine.SympyGF` (default) and
  :class:`~prodigy.distribution.gf.ginac.engine.GinacGF`, which implement only the CAS hooks. The package was
  called ``prodigy.distribution.pgf`` until v0.7.0 (#572); the old name forwards with a ``DeprecationWarning`` until
  v0.8.0.
* :mod:`prodigy.distribution.kernel`: exact arithmetic on rational functions (FLINT).
* :mod:`prodigy.distribution.display` and :mod:`prodigy.distribution.engine_text`: how closed forms are spelled
  and read.

It owns the meaning of a program state, not which engine is chosen, loops or results (``prodigy.analysis``).
The modules at the old paths (``fast_generating_function``, ``equality``, …) only
re-export their names until the end of v0.7.0.
"""

from .distribution import CommonDistributionsFactory, Distribution
from .errors import NonFiniteMarginalError, UndecidedComparisonError, ZeroDivisorError, known_convergent_series
from .values import (Difference, DistributionParam, MarginalType, MassVerdict, NegativeCoefficient, Proven, Refuted,
                     State, Undecided, Verdict)
# after the interface: the rules of gf/ import names of this package (#572)
from .gf.generating_function import GeneratingFunction

# the API of the package (#379, step 1)
__all__ = ["CommonDistributionsFactory", "Distribution", "GeneratingFunction", "DistributionParam", "MarginalType",
           "NonFiniteMarginalError", "ZeroDivisorError", "State", "Verdict", "Proven", "Refuted", "Undecided",
           "Difference", "MassVerdict", "NegativeCoefficient", "known_convergent_series", "UndecidedComparisonError"]
