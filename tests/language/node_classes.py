"""The node classes of the AST, for the tests that check one handler per class (type checker, printer)."""
from typing import Set

from prodigy.language.ast import SubstExpr

NOT_IN_PROGRAMS = {SubstExpr}
"""Expressions that program transformations build, never the parser: no type rule and no `.ppy` syntax (printed as
their `repr`)."""


def node_classes(base: type) -> Set[type]:
    """The node classes of the AST below ``base`` (not the private helpers of program transformations, such as
    the bound expressions of :mod:`prodigy.language.substitute`)."""
    found = set()
    for cls in base.__subclasses__():
        found |= node_classes(cls)
        if cls.__module__.startswith("prodigy.language.ast."):
            found.add(cls)
    return found
