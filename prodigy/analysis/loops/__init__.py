"""
Loops: the vocabulary of loop strategies (:mod:`~prodigy.analysis.loops.api`), their registry
(:mod:`~prodigy.analysis.loops.registry`), the built-in strategies (:mod:`~prodigy.analysis.loops.iteration`,
:mod:`~prodigy.analysis.loops.exploration`, :mod:`~prodigy.analysis.loops.invariants`,
:mod:`~prodigy.analysis.loops.ai`, :mod:`~prodigy.analysis.loops.auto`) and their registration
(:mod:`~prodigy.analysis.loops.builtin`).

The modules ``loops.unrolling`` and ``loops.invariants.park`` are the deprecated names of v0.6 (removed in v0.8.0):
:class:`_RenamedModules` imports them as the (same) module objects of ``loops.iteration`` and
``loops.invariants.program_equivalence``, with a ``DeprecationWarning``, as :mod:`prodigy.analysis.loops.rules`
does for the old rule modules (#583).
"""
import importlib
import importlib.abc
import importlib.machinery
import sys
import warnings
from types import ModuleType
from typing import Dict, Optional, Sequence

_RENAMED: Dict[str, str] = {
    "prodigy.analysis.loops.unrolling": "prodigy.analysis.loops.iteration",
    "prodigy.analysis.loops.invariants.park": "prodigy.analysis.loops.invariants.program_equivalence",
}


class _RenamedModules(importlib.abc.MetaPathFinder, importlib.abc.Loader):
    """Imports an old module of :data:`_RENAMED` as the module object of its new name (until v0.8.0)."""

    def find_spec(self, fullname: str, path: Optional[Sequence[str]],
                  target: Optional[ModuleType] = None) -> Optional[importlib.machinery.ModuleSpec]:
        del path, target  # the alias does not depend on where the finder looks
        return importlib.machinery.ModuleSpec(fullname, self) if fullname in _RENAMED else None

    def create_module(self, spec: importlib.machinery.ModuleSpec) -> ModuleType:
        new = _RENAMED[spec.name]
        warnings.warn(f"{spec.name} was renamed to {new} in v0.7.0; the old name is removed in v0.8.0",
                      DeprecationWarning, stacklevel=2)
        return importlib.import_module(new)

    def exec_module(self, module: ModuleType) -> None:
        """The new module is already executed."""


if not any(isinstance(finder, _RenamedModules) for finder in sys.meta_path):
    sys.meta_path.insert(0, _RenamedModules())
