"""
Re-exports the GiNaC engine :mod:`prodigy.distribution.gf.ginac.engine` (moved in #511) until the end of v0.7.0.
``GinacPGF``, ``FPS`` and ``ProdigyPGF`` are the deprecated names of
:class:`~prodigy.distribution.gf.ginac.engine.GinacGF`, which is the engine and its factory at once; they come
from the engine module's ``__getattr__``, with a ``DeprecationWarning`` (#572).
"""

from prodigy.distribution.gf.ginac.engine import (
    GinacGF,
    __getattr__,
)

__all__ = ["GinacGF"]
