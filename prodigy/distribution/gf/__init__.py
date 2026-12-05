"""
The shared logic of generating functions (#511, ``docs/source/architecture.md``):
:class:`~prodigy.distribution.gf.generating_function.GeneratingFunction` implements the
:class:`~prodigy.distribution.distribution.Distribution` interface on generating functions, with the case analysis
of every operation and the proof rules (:mod:`prodigy.distribution.gf.rules`). The engines
(:mod:`prodigy.distribution.gf.sympy`, :mod:`prodigy.distribution.gf.ginac`) implement only the CAS hooks of
:class:`~prodigy.distribution.gf.hooks.PGFHooks`.

The logic is split into layers, each a module: :mod:`~prodigy.distribution.gf.base` (names, comparisons,
marginals and convergence proofs), :mod:`~prodigy.distribution.gf.filtering` (filters and the queries computed with
them), :mod:`~prodigy.distribution.gf.updating` (updates and their case splits) and
:mod:`~prodigy.distribution.gf.generating_function` (the factories). The package was called
``prodigy.distribution.pgf`` until v0.7.0 (#572); the old name imports these modules with a ``DeprecationWarning``
until v0.8.0.
"""
