"""
The example catalog: the programs of ``pgfexamples`` and their uses (``docs/source/examples.md``).

Every program ``<name>.ppy`` has a sidecar ``<name>.toml`` next to it that says what the program is (``id``, title,
tags, provenance, licence, an intended ``variant_of`` another program) and how it is used: one table per use under
``uses`` (the task, the loop decisions, the input distribution, the second program or the invariants, the engines,
the outcome recorded on ``main``, the suites that list it). Companions (invariants, the second program of an
equivalence) are ``.ppy`` files that a use refers to; they have no sidecar.

:meth:`Catalog.load` reads a folder. A folder without any sidecar (a user's own folder given to
``prodigy web --examples``) is read by the first-line rules of :mod:`prodigy.examples.legacy`; in a folder with
sidecars, a ``.ppy`` that is neither a program with a sidecar nor a companion is read by those rules too.

The package imports the standard library and ``prodigy.language`` (for the first-line rules) only: the catalog is
data about Prodigy, never input to its analysis (``tests/test_layering.py``).
"""
from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Dict, FrozenSet, Iterable, List, Mapping, Optional, Sequence, Tuple, Union

from prodigy.examples.legacy import scan as scan_first_lines
from prodigy.examples.model import (CatalogError, ExampleProgram, Provenance, SimulatorHints, TomlValue,
                                    Use, Variant, title_from_stem)
from prodigy.examples.schema import (DEFAULT_TIME_LIMIT, ENGINES, GUI_KEYS, LICENCE, OUTCOMES, PROGRAM_KEYS,
                                     PROVENANCE_RELATIONS, PROVENANCE_SOURCES, SCHEMA_VERSION, SIMULATOR_KEYS, SUITES,
                                     TAGS, TASKS, USE_KEYS)

if sys.version_info >= (3, 11):
    import tomllib
else:  # pragma: no cover - Prodigy needs 3.11; kept so that the import error names the cause
    raise ImportError("the example catalog needs Python 3.11 (tomllib)")


def default_root() -> Optional[Path]:
    """
    ``pgfexamples`` of the source checkout this package lives in, or the copy inside the installed package
    (``prodigy/pgfexamples``, see ``pyproject.toml``), if present.
    """
    here = Path(__file__).resolve()
    for parent in here.parents:
        candidate = parent / "pgfexamples"
        if candidate.is_dir():
            return candidate
    return None


class _Reader:
    """Reads one sidecar into an :class:`ExampleProgram`, collecting what is wrong with it."""

    def __init__(self, sidecar: Path, root: Path, problems: List[str]):
        self.sidecar = sidecar
        self.where = sidecar.relative_to(root).as_posix()
        self.problems = problems

    def problem(self, text: str) -> None:
        self.problems.append(f"{self.where}: {text}")

    def unknown_keys(self, table: Mapping[str, TomlValue], allowed: FrozenSet[str], what: str) -> None:
        for key in sorted(set(table) - allowed):
            self.problem(f"unknown key {key!r} in {what}")

    def strings(self, value: object, what: str, allowed: Optional[Iterable[str]] = None) -> Tuple[str, ...]:
        if not isinstance(value, list) or not all(isinstance(v, str) for v in value):
            self.problem(f"{what} must be a list of strings")
            return ()
        if allowed is not None:
            allowed = frozenset(allowed)
            for v in value:
                if v not in allowed:
                    self.problem(f"{what}: unknown value {v!r}")
        return tuple(value)

    def path(self, value: object, what: str) -> Optional[Path]:
        if not isinstance(value, str):
            self.problem(f"{what} must be a path (string)")
            return None
        path = (self.sidecar.parent / value).resolve()
        if not path.is_file():
            self.problem(f"{what} {value!r} does not exist")
        return path

    def read(self) -> Optional[ExampleProgram]:
        try:
            data = tomllib.loads(self.sidecar.read_text(encoding="utf-8"))
        except (OSError, tomllib.TOMLDecodeError) as exc:
            self.problem(f"cannot be read: {exc}")
            return None
        self.unknown_keys(data, PROGRAM_KEYS, "the program")
        if data.get("schema") != SCHEMA_VERSION:
            self.problem(f"schema must be {SCHEMA_VERSION}")
        program_path = self.sidecar.with_suffix(".ppy")
        if not program_path.is_file():
            self.problem(f"no program {program_path.name}")
        ident = data.get("id")
        if not isinstance(ident, str) or not ident:
            self.problem("id must be a non-empty string")
            ident = self.sidecar.stem
        tags = frozenset(self.strings(data.get("tags", []), "tags", TAGS))
        program = ExampleProgram(
            id=ident, path=program_path.resolve(), title=str(data.get("title") or title_from_stem(program_path.stem)),
            summary=str(data.get("summary", "")), tags=tags, licence=str(data.get("licence", LICENCE)),
            provenance=self.provenance(data.get("provenance", [])), variant_of=self.variant(data.get("variant_of")),
            golden=bool(data.get("golden", False)), simulator=self.simulator(data.get("simulator", {})),
            sidecar=self.sidecar.resolve())
        uses = data.get("uses", {})
        if not isinstance(uses, dict) or not uses:
            self.problem("needs at least one table under uses")
            uses = {}
        object.__setattr__(program, "uses", tuple(self.use(program, name, table) for name, table in uses.items()))
        return program

    def provenance(self, value: object) -> Tuple[Provenance, ...]:
        if not isinstance(value, list):
            self.problem("provenance must be a list of tables")
            return ()
        out = []
        for entry in value:
            if not isinstance(entry, dict):
                self.problem("provenance must be a list of tables")
                continue
            self.unknown_keys(entry, frozenset({"source", "name", "relation", "difference"}), "provenance")
            item = Provenance(str(entry.get("source", "")), str(entry.get("name", "")),
                              str(entry.get("relation", "original")), str(entry.get("difference", "")))
            if item.source not in PROVENANCE_SOURCES:
                self.problem(f"provenance: unknown source {item.source!r}")
            if item.relation not in PROVENANCE_RELATIONS:
                self.problem(f"provenance: unknown relation {item.relation!r}")
            if item.relation == "variant" and not item.difference:
                self.problem(f"provenance {item}: a variant names its difference")
            out.append(item)
        return tuple(out)

    def variant(self, value: object) -> Optional[Variant]:
        if value is None:
            return None
        if not isinstance(value, dict) or not value.get("program") or not value.get("difference"):
            self.problem("variant_of needs program and difference")
            return None
        return Variant(str(value["program"]), str(value["difference"]))

    def simulator(self, value: object) -> SimulatorHints:
        if not isinstance(value, dict):
            self.problem("simulator must be a table")
            return SimulatorHints()
        self.unknown_keys(value, SIMULATOR_KEYS, "simulator")
        return SimulatorHints(str(value.get("skip", "")), float(value.get("slow", 0)), int(value.get("unroll", 0)))

    def use(self, program: ExampleProgram, name: str, table: object) -> Use:
        what = f"use {name!r}"
        if not isinstance(table, dict):
            self.problem(f"{what} must be a table")
            table = {}
        self.unknown_keys(table, USE_KEYS, what)
        task = table.get("task")
        if task not in TASKS:
            self.problem(f"{what}: unknown task {task!r}")
            task = "inference"
        decisions = table.get("decisions", {})
        if not isinstance(decisions, dict):
            self.problem(f"{what}: decisions must be a table")
            decisions = {}
        expect = table.get("expect", {})
        if not isinstance(expect, dict):
            self.problem(f"{what}: expect must be a table of engine = outcome")
            expect = {}
        for engine, outcome in expect.items():
            if engine not in ENGINES or outcome not in OUTCOMES:
                self.problem(f"{what}: expect {engine} = {outcome!r} is not an engine and an outcome")
        gui = table.get("gui", {})
        if not isinstance(gui, dict):
            self.problem(f"{what}: gui must be a table")
            gui = {}
        self.unknown_keys(gui, GUI_KEYS, f"{what}.gui")
        category = self.strings(gui["category"], f"{what}.gui.category") if "category" in gui else None
        other = self.path(table["other"], f"{what}: other") if "other" in table else None
        invariants = tuple(p for p in (self.path(v, f"{what}: invariant")
                                       for v in self.strings(table.get("invariants", []), f"{what}: invariants"))
                           if p is not None)
        return Use(program=program, name=name, task=str(task), decisions=dict(decisions),
                   input=_optional_str(table.get("input")), other=other, invariants=invariants,
                   template=_optional_str(table.get("template")),
                   engines=frozenset(self.strings(table.get("engines", sorted(ENGINES)), f"{what}: engines",
                                                  ENGINES)),
                   expect={str(k): str(v) for k, v in expect.items()},
                   expect_values={str(k): str(v) for k, v in dict(table.get("expect_values", {})).items()},
                   tags=frozenset(self.strings(table.get("tags", []), f"{what}: tags", TAGS)),
                   slow=bool(table.get("slow", False)),
                   time_limit=float(table.get("time_limit", DEFAULT_TIME_LIMIT)),
                   known_issue=str(table.get("known_issue", "")),
                   suites=frozenset(self.strings(table.get("suites", []), f"{what}: suites", SUITES)),
                   gui_category=category, gui_title=_optional_str(gui.get("title")))


def _optional_str(value: object) -> Optional[str]:
    return None if value is None else str(value)


class Catalog:
    """The programs of a folder and their uses."""

    def __init__(self, root: Path, programs: Sequence[ExampleProgram], problems: Sequence[str] = (),
                 legacy: bool = False):
        self.root = root
        self.programs: Tuple[ExampleProgram, ...] = tuple(programs)
        self.problems: Tuple[str, ...] = tuple(problems)
        self.legacy = legacy
        """True if no sidecar was found and the programs come from the first-line rules."""
        self._by_id: Dict[str, ExampleProgram] = {}
        duplicates = []
        for program in self.programs:
            if program.id in self._by_id:
                duplicates.append(f"id {program.id!r} is used twice")
            self._by_id[program.id] = program
        self.problems += tuple(duplicates)

    @classmethod
    def load(cls, root: Union[str, os.PathLike]) -> "Catalog":
        """The catalog of ``root``: its sidecars, or the first-line rules for a folder without any."""
        path = Path(root).resolve()
        sidecars = sorted(path.rglob("*.toml")) if path.is_dir() else []
        if not sidecars:
            return cls.from_first_lines(path)
        problems: List[str] = []
        programs = [p for p in (_Reader(s, path, problems).read() for s in sidecars) if p is not None]
        covered = {p.path for p in programs}
        for program in programs:
            for use in program.uses:
                covered.update(p for p in (use.other, *use.invariants) if p is not None)
        return cls(path, programs + scan_first_lines(path, exclude=covered), problems)

    @classmethod
    def from_first_lines(cls, root: Union[str, os.PathLike]) -> "Catalog":
        """The catalog of ``root`` by the first-line rules alone (:mod:`prodigy.examples.legacy`)."""
        path = Path(root).resolve()
        return cls(path, scan_first_lines(path), legacy=True)

    def program(self, program_id: str) -> ExampleProgram:
        try:
            return self._by_id[program_id]
        except KeyError:
            raise CatalogError(f"no program {program_id!r} in the catalog {self.root}") from None

    def use(self, use_id: str) -> Use:
        program_id, _, name = use_id.rpartition("/")
        return self.program(program_id).use(name)

    def uses(self, *, task: Optional[str] = None, suite: Optional[str] = None, tag: Optional[str] = None,
             engine: Optional[str] = None) -> Tuple[Use, ...]:
        """The uses with the given task, suite, tag (of the use or its program) and engine."""
        return tuple(use for program in self.programs for use in program.uses
                     if (task is None or use.task == task) and (suite is None or suite in use.suites)
                     and (tag is None or tag in use.all_tags) and (engine is None or engine in use.engines))

    def files(self) -> Tuple[Path, ...]:
        """Every program and companion, sorted."""
        found = set()
        for program in self.programs:
            found.add(program.path)
            for use in program.uses:
                found.update(p for p in (use.other, *use.invariants) if p is not None)
        return tuple(sorted(found))
