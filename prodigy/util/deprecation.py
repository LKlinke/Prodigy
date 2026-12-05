"""
Deprecated and removed names of a module, answered by its module ``__getattr__`` (PEP 562).

A renamed name gives the object under its new name, with a ``DeprecationWarning`` that names the new one; a
removed name raises an :class:`ImportError` with a message that names the replacement, so that
``from module import old`` fails loudly instead of silently meaning something else.
"""
import sys
import warnings
from typing import Callable, Mapping, Optional

__all__ = ["module_getattr"]


def module_getattr(module: str, renamed: Mapping[str, str], *, since: str, until: str,
                   removed: Optional[Mapping[str, str]] = None) -> Callable[[str], object]:
    """
    The ``__getattr__`` of the module ``module`` (its ``__name__``): ``renamed`` maps each old name to the name of
    the same object in that module, which exists until ``until``; ``removed`` maps each removed name to the
    message of its :class:`ImportError`. Any other unknown name is the usual :class:`AttributeError`.
    """
    removed = dict(removed or {})

    def __getattr__(name: str) -> object:
        if name in removed:
            raise ImportError(removed[name], name=module)
        if name in renamed:
            new = renamed[name]
            warnings.warn(f"{name} was renamed to {new} ({module}) in {since}; the old name is removed in {until}",
                          DeprecationWarning, stacklevel=2)
            return getattr(sys.modules[module], new)
        raise AttributeError(f"module {module!r} has no attribute {name!r}")

    return __getattr__
