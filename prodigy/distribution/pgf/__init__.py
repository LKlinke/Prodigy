"""
==============================
``prodigy.distribution.pgf``
==============================

Deprecated: the package was renamed to :mod:`prodigy.distribution.gf` in v0.7.0 (#572). Importing
``prodigy.distribution.pgf`` or one of its modules gives a ``DeprecationWarning`` and the module of
:mod:`prodigy.distribution.gf` (``prodigy.distribution.pgf.pgf`` is
:mod:`prodigy.distribution.gf.generating_function`). The old class names (``PGF``, ``SympyPGF``, ``GinacPGF``,
``FPS``, ``ProdigyPGF``, ``GeneratingFunctionSettings``) are deprecated names on those modules. The former alias
``GeneratingFunction`` of the SymPy engine is never forwarded: it raises an :class:`ImportError`. This package is
removed in v0.8.0.
"""
import importlib
import importlib.abc
import importlib.machinery
import sys
import warnings
from types import ModuleType
from typing import Dict, Optional, Sequence

warnings.warn("prodigy.distribution.pgf was renamed to prodigy.distribution.gf in v0.7.0; the old name is removed "
              "in v0.8.0", DeprecationWarning, stacklevel=2)

_OLD = "prodigy.distribution.pgf"
_NEW = "prodigy.distribution.gf"
_RENAMED_MODULES: Dict[str, str] = {"pgf": "generating_function"}


class _Alias(importlib.abc.MetaPathFinder, importlib.abc.Loader):
    """Imports ``prodigy.distribution.pgf.<module>`` as the (same) module object of
    ``prodigy.distribution.gf.<module>``."""

    def find_spec(self, fullname: str, path: Optional[Sequence[str]],
                  target: Optional[ModuleType] = None) -> Optional[importlib.machinery.ModuleSpec]:
        del path, target  # the alias does not depend on where the finder looks
        if not fullname.startswith(_OLD + "."):
            return None
        return importlib.machinery.ModuleSpec(fullname, self)

    def create_module(self, spec: importlib.machinery.ModuleSpec) -> ModuleType:
        parts = spec.name[len(_OLD) + 1:].split(".")
        parts[0] = _RENAMED_MODULES.get(parts[0], parts[0])
        return importlib.import_module(".".join([_NEW] + parts))

    def exec_module(self, module: ModuleType) -> None:
        """The module of :mod:`prodigy.distribution.gf` is already executed."""


if not any(isinstance(finder, _Alias) for finder in sys.meta_path):
    sys.meta_path.insert(0, _Alias())
