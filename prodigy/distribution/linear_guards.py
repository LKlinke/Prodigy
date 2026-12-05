"""Re-exports :mod:`prodigy.distribution.gf.rules.linear_guards` (moved in #511) until the end of v0.7.0."""

from prodigy.distribution.gf.rules.linear_guards import (
    DifferenceComparison,
    LinearForm,
    difference_comparison,
    normalize_guard,
)

__all__ = ["DifferenceComparison", "LinearForm", "difference_comparison", "normalize_guard"]
