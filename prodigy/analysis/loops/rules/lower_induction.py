"""
Deprecated: the module ``lower_induction`` was renamed to
:mod:`prodigy.analysis.loops.rules.lower_bound_by_finite_subinvariant` in v0.7.0 (#572,
``docs/source/design-measure.md`` §6.2). Importing it gives a ``DeprecationWarning`` and that module, whose deprecated
names answer the old names of this one. This module is removed in v0.8.0.
"""
import sys
import warnings

from prodigy.analysis.loops.rules import lower_bound_by_finite_subinvariant as _new

warnings.warn("prodigy.analysis.loops.rules.lower_induction was renamed to "
              "prodigy.analysis.loops.rules.lower_bound_by_finite_subinvariant in v0.7.0; the old name is removed in "
              "v0.8.0",
              DeprecationWarning, stacklevel=2)
sys.modules[__name__] = _new
