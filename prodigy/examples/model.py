"""
The data of the example catalog: programs, their uses and what a sidecar says about them (``docs/source/examples.md``).

:mod:`prodigy.examples.catalog` reads them from sidecars, :mod:`prodigy.examples.legacy` from first lines. This module
imports only the standard library and the schema.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, FrozenSet, List, Mapping, Optional, Tuple, Union

from prodigy.examples.schema import COMMANDS, DEFAULT_TIME_LIMIT, ENGINES, LICENCE, TASK_CATEGORY

TomlValue = Union[str, int, float, bool, List["TomlValue"], Dict[str, "TomlValue"]]
"""A value read from a sidecar."""

DecisionSpec = Union[str, Mapping[str, TomlValue]]
"""A loop decision as :class:`prodigy.analysis.session.AnalysisSession` takes it: ``"linear_program_search"``,
``"iterate:iterations=25"`` or ``{"strategy": …, "params": {…}}``."""


class CatalogError(ValueError):
    """An unknown program or use id."""


@dataclass(frozen=True)
class Provenance:
    """Where a program comes from, or which program of an external suite it corresponds to."""
    source: str
    name: str
    relation: str = "original"
    difference: str = ""

    def __str__(self) -> str:
        text = f"{self.source}:{self.name}"
        if self.relation != "original":
            text += f" ({self.relation}{': ' + self.difference if self.difference else ''})"
        return text


@dataclass(frozen=True)
class Variant:
    """An intended variant of another program of the catalog, and what is different."""
    program: str
    difference: str


@dataclass(frozen=True)
class SimulatorHints:
    """How ``tests/simulation/test_examples.py`` compares the program with the simulator."""
    skip: str = ""     # the reason it is not compared
    slow: float = 0.0  # seconds of analysis and simulation, if more than a few (only nightly then)
    unroll: int = 0    # unrolling depth, if smaller than the test's default


@dataclass(frozen=True)
class Use:
    """One way a program is run."""
    program: "ExampleProgram" = field(repr=False, compare=False)
    name: str
    task: str
    decisions: Mapping[str, DecisionSpec] = field(default_factory=dict)
    input: Optional[str] = None
    other: Optional[Path] = None
    invariants: Tuple[Path, ...] = ()
    template: Optional[str] = None
    engines: FrozenSet[str] = ENGINES
    expect: Mapping[str, str] = field(default_factory=dict)
    expect_values: Mapping[str, str] = field(default_factory=dict)
    tags: FrozenSet[str] = frozenset()
    slow: bool = False
    time_limit: float = DEFAULT_TIME_LIMIT
    known_issue: str = ""
    suites: FrozenSet[str] = frozenset()
    gui_category: Optional[Tuple[str, ...]] = None
    gui_title: Optional[str] = None

    @property
    def id(self) -> str:  # pylint: disable=invalid-name
        """``<program id>/<use name>``, also the GUI's example id."""
        return f"{self.program.id}/{self.name}"

    @property
    def command(self) -> str:
        """The CLI command of the use; ``skip`` for a known issue (as the first line said before the catalog)."""
        if self.known_issue:
            return "skip"
        if self.task == "inference" and _strategy_names(self.decisions) == {"linear_program_search"}:
            return "analyze"  # with --loop linear-program-search, as for the task bounds
        return COMMANDS[self.task]

    @property
    def category(self) -> Tuple[str, ...]:
        """The GUI category: ``gui.category``, or the task's folder name plus ``loop_free``/``loopy``."""
        if self.gui_category is not None:
            return self.gui_category
        first = TASK_CATEGORY[self.task]
        if self.task in ("inference", "equivalence"):
            return (first, "loopy" if "loopy" in self.program.tags else "loop_free")
        return (first,)

    @property
    def title(self) -> str:
        return self.gui_title or self.program.title

    @property
    def all_tags(self) -> FrozenSet[str]:
        return self.program.tags | self.tags


@dataclass(frozen=True)
class ExampleProgram:
    """A program of the catalog with its uses."""
    id: str  # pylint: disable=invalid-name
    path: Path
    title: str
    summary: str = ""
    tags: FrozenSet[str] = frozenset()
    licence: str = LICENCE
    provenance: Tuple[Provenance, ...] = ()
    variant_of: Optional[Variant] = None
    golden: bool = False
    simulator: SimulatorHints = SimulatorHints()
    uses: Tuple[Use, ...] = field(default=(), compare=False)
    sidecar: Optional[Path] = None

    def source(self) -> str:
        return self.path.read_text(encoding="utf-8")

    def use(self, name: str) -> Use:
        for use in self.uses:
            if use.name == name:
                return use
        raise CatalogError(f"program {self.id!r} has no use {name!r}")


def _strategy_names(decisions: Mapping[str, DecisionSpec]) -> set:
    names = set()
    for spec in decisions.values():
        if isinstance(spec, str):
            names.add(spec.split(":", 1)[0])
        else:
            names.add(str(spec.get("strategy", "")))
    return names


def title_from_stem(stem: str) -> str:
    """``coin_until_tails`` -> ``Coin until tails``."""
    text = stem.replace("_", " ").strip()
    return text[:1].upper() + text[1:]
