"""
The example catalog of ``pgfexamples``: programs, their uses, and the first-line rules for folders without a
catalog (``docs/source/examples.md``).

The package imports the standard library and, for the program comparison of :mod:`prodigy.examples.identity` and
the first-line rules, ``prodigy.language``. ``prodigy.language``, ``prodigy.distribution``, ``prodigy.analysis`` and
the simulator never import it: the examples are data about Prodigy, not input to its decisions
(``tests/test_layering.py``).
"""
from prodigy.examples.catalog import Catalog, default_root
from prodigy.examples.model import (CatalogError, DecisionSpec, ExampleProgram, Provenance, SimulatorHints, Use,
                                    Variant)

__all__ = ["Catalog", "CatalogError", "DecisionSpec", "ExampleProgram", "Provenance", "SimulatorHints", "Use",
           "Variant", "default_root"]
