"""
The proof rules for loops (``docs/source/loop-rules.md``, #552): the operators
(:mod:`~prodigy.analysis.loops.rules.operators`: the occupation-time step and the step where the guard holds), the
rules :mod:`~prodigy.analysis.loops.rules.lower_bound_by_iteration`,
:mod:`~prodigy.analysis.loops.rules.lower_bound_by_finite_subinvariant` and
:mod:`~prodigy.analysis.loops.rules.upper_bound_by_superinvariant` (with its second-order variant), and what they
share (:mod:`~prodigy.analysis.loops.rules.common`): the outcome type, the premises a superinvariant and a finite
subinvariant share, the series identity and the two conditions on ``observe``. Rules are named
``<result>_by_<property of the candidate>`` and only check a given candidate. The strategies are combinations of a
candidate source, one or two of these rules, a stopping policy and a presentation; a result is exact or a bound only
if a rule proves it.

The modules ``kleene``, ``park``, ``lower_induction`` and ``exact_fixed_point`` are the deprecated names of v0.6
(removed in v0.8.0). ``exact_fixed_point`` is a module of its own (a wrapper that applies the pair of rules); the
other three have no file: :class:`_RenamedModules` imports ``rules.kleene`` as the (same) module object of
``rules.lower_bound_by_iteration``, with a ``DeprecationWarning``, as ``prodigy.distribution.pgf`` does for its
modules (#580). A file that replaced itself in ``sys.modules`` would be a second file of the new module, which
pytest's collection of doctests refuses ("import file mismatch").
"""
import importlib
import importlib.abc
import importlib.machinery
import warnings
import sys
from types import ModuleType
from typing import Dict, Optional, Sequence

_PACKAGE = "prodigy.analysis.loops.rules"
_RENAMED: Dict[str, str] = {"kleene": "lower_bound_by_iteration", "park": "upper_bound_by_superinvariant",
                            "lower_induction": "lower_bound_by_finite_subinvariant"}


class _RenamedModules(importlib.abc.MetaPathFinder, importlib.abc.Loader):
    """Imports the old module ``rules.<old>`` as the module object of ``rules.<new>`` (until v0.8.0)."""

    def find_spec(self, fullname: str, path: Optional[Sequence[str]],
                  target: Optional[ModuleType] = None) -> Optional[importlib.machinery.ModuleSpec]:
        del path, target  # the alias does not depend on where the finder looks
        package, _, name = fullname.rpartition(".")
        if package != _PACKAGE or name not in _RENAMED:
            return None
        return importlib.machinery.ModuleSpec(fullname, self)

    def create_module(self, spec: importlib.machinery.ModuleSpec) -> ModuleType:
        new = f"{_PACKAGE}.{_RENAMED[spec.name.rpartition('.')[2]]}"
        warnings.warn(f"{spec.name} was renamed to {new} in v0.7.0; the old name is removed in v0.8.0",
                      DeprecationWarning, stacklevel=2)
        return importlib.import_module(new)

    def exec_module(self, module: ModuleType) -> None:
        """The new module is already executed."""


if not any(isinstance(finder, _RenamedModules) for finder in sys.meta_path):
    sys.meta_path.insert(0, _RenamedModules())
