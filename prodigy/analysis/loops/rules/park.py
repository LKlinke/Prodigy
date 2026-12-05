"""
Deprecated: the module ``park`` was renamed to
:mod:`prodigy.analysis.loops.rules.upper_bound_by_superinvariant` in v0.7.0 (#572, ``docs/source/design-measure.md``
§6.2). Importing it gives a ``DeprecationWarning`` and that module, whose deprecated names answer the old names of
this one. This module is removed in v0.8.0.
"""
import sys
import warnings

from prodigy.analysis.loops.rules import upper_bound_by_superinvariant as _new

warnings.warn("prodigy.analysis.loops.rules.park was renamed to "
              "prodigy.analysis.loops.rules.upper_bound_by_superinvariant in v0.7.0; the old name is removed in v0.8.0",
              DeprecationWarning, stacklevel=2)
sys.modules[__name__] = _new
