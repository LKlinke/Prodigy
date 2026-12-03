"""
The example catalog for the tests: programs and their uses by id (``docs/source/examples.md``).

Tests name examples by id, never by a path into the examples folder (``test_catalog.py`` checks that), so that moving
a file does not touch them. An unknown id fails with :class:`prodigy.examples.CatalogError`. A group of examples is
selected by a query (task, suite, tag) or by its GUI category, which the sidecars keep when files move.
"""
from pathlib import Path
from typing import Tuple

from prodigy.examples import Catalog, ExampleProgram, Use

ROOT = Path(__file__).resolve().parents[2] / "pgfexamples"
CATALOG = Catalog.load(ROOT)


def program(program_id: str) -> ExampleProgram:
    return CATALOG.program(program_id)


def example(program_id: str) -> Path:
    """The file of the program ``program_id``."""
    return CATALOG.program(program_id).path


def example_source(program_id: str) -> str:
    return CATALOG.program(program_id).source()


def use(use_id: str) -> Use:
    return CATALOG.use(use_id)


def uses(**query: str) -> Tuple[Use, ...]:
    """The uses with the given ``task``, ``suite``, ``tag`` and ``engine`` (:meth:`Catalog.uses`)."""
    return CATALOG.uses(**query)


def in_category(*parts: str) -> Tuple[Use, ...]:
    """The uses shown in the GUI category ``parts`` or below it (``("lower_bounds", "exact")``), by use id."""
    return tuple(sorted((u for p in CATALOG.programs for u in p.uses if u.category[:len(parts)] == parts),
                        key=lambda u: u.id))


def all_files() -> Tuple[Path, ...]:
    """Every program and companion file of the catalog, sorted."""
    return tuple(sorted(CATALOG.files()))
