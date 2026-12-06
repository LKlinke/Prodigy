"""
The example library of the web GUI: the uses of the example catalog (:mod:`prodigy.examples`) in the suite ``gui``.

Each use becomes an entry with a suggested setup for the GUI: an invariant per loop (an equivalence whose second
program is the invariant, or one invariant file per loop), the loop decisions of the use (their strategies,
e.g. ``rational_function_enumeration``, ``linear_program_search``, ``iterate``), and the input distribution. For an
equivalence it also loads the second program (``other``), which the GUI compares with the first.

The entry's id is the use's id (``<program>/<use>``); in a folder without sidecars, read by the first-line rules
(:mod:`prodigy.examples.legacy`), it is the program's path in the folder, as before the catalog.
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

from prodigy.examples import Catalog, Use, default_root
from prodigy.examples.legacy import EXTENSIONS
from prodigy.language.expression_allowlist import to_ppy

_CATEGORY_TITLES = {
    "inference": "Inference",
    "equivalence": "Equivalence",
    "invariant_synthesis": "Invariant synthesis",
    "template_parameter_synthesis": "Parameter synthesis",
    "independence": "Independence",
    "loop_free": "loop-free",
    "loopy": "with loops",
    "conditioning": "conditioning",
}

default_examples_dir = default_root
"""``pgfexamples`` of the checkout or of the installed package (:func:`prodigy.examples.default_root`)."""


@dataclass
class Example:
    id: str  # pylint: disable=invalid-name
    title: str
    category: List[str]
    command: str
    args: List[str] = field(default_factory=list)
    known_issue: bool = False

    def to_json(self) -> Dict[str, Any]:
        return {
            "id": self.id,
            "title": self.title,
            "category": self.category,
            "category_title": " · ".join(_CATEGORY_TITLES.get(c, c.replace("_", " ")) for c in self.category),
            "command": self.command,
            "known_issue": self.known_issue,
        }


class ExampleLibrary:
    def __init__(self, root: Optional[Union[str, os.PathLike]]):
        self.root = Path(root).resolve() if root else None
        self._catalog: Optional[Catalog] = None
        self._examples: Optional[Dict[str, Use]] = None

    @property
    def catalog(self) -> Optional[Catalog]:
        if self._catalog is None and self.root is not None and self.root.is_dir():
            self._catalog = Catalog.load(self.root)
        return self._catalog

    def _entries(self) -> Dict[str, Use]:
        if self._examples is None:
            catalog = self.catalog
            uses = sorted(catalog.uses(suite="gui"), key=lambda u: (u.category, u.title, u.id)) \
                if catalog is not None and not catalog.legacy else \
                list(catalog.uses(suite="gui")) if catalog is not None else []
            self._examples = {self._id(use): use for use in uses}
        return self._examples

    def _id(self, use: Use) -> str:
        if self.catalog is not None and self.catalog.legacy and self.root is not None:
            return use.program.path.relative_to(self.root).as_posix()
        return use.id

    def _relative(self, path: Path) -> str:
        assert self.root is not None
        return path.relative_to(self.root).as_posix()

    def _example(self, example_id: str, use: Use) -> Example:
        args = [self._relative(use.other)] if use.other is not None else []
        args += [use.input] if use.input else []
        args += ["--invariant", use.template] if use.template else []
        return Example(id=example_id, title=use.title, category=list(use.category), command=use.command,
                       args=args, known_issue=bool(use.known_issue))

    @property
    def examples(self) -> List[Example]:
        return [self._example(example_id, use) for example_id, use in self._entries().items()]

    def list(self) -> List[Dict[str, Any]]:
        return [example.to_json() for example in self.examples]

    def _resolve(self, example_id: str) -> Path:
        """A program file of the folder, for an id that is not an entry (any ``.ppy`` below the root)."""
        if self.root is None:
            raise FileNotFoundError(example_id)
        path = (self.root / example_id).resolve()
        if self.root not in path.parents or path.suffix not in EXTENSIONS or not path.is_file():
            raise FileNotFoundError(example_id)
        return path

    def load(self, example_id: str) -> Dict[str, Any]:
        """Source, example data and suggested setup of an example. Raises ``FileNotFoundError`` for an
        unknown example."""
        use = self._entries().get(example_id)
        path = use.program.path if use is not None else self._resolve(example_id)
        source = path.read_text(encoding="utf-8")
        suggestion = self._suggest(use)
        # "syntax" stays in the response for compatibility: every example is .ppy
        data: Dict[str, Any] = {"id": example_id, "syntax": "ppy", "source": source,
                                "example": self._example(example_id, use).to_json() if use else None,
                                "suggestion": suggestion, "file_name": path.name}
        if use is not None and use.command == "check_equality" and use.other is not None:
            data["other"] = {"id": self._relative(use.other), "source": use.other.read_text(encoding="utf-8"),
                             "syntax": "ppy", "file_name": use.other.name}
        if suggestion["input_distribution"]:
            suggestion["input_distribution"] = to_ppy(suggestion["input_distribution"])
        return data

    def _suggest(self, use: Optional[Use]) -> Dict[str, Any]:
        suggestion: Dict[str, Any] = {"decisions": {}, "input_distribution": None, "note": ""}
        if use is None:
            return suggestion
        if len(use.invariants) >= 2:
            suggestion["decisions"] = {
                str(i): {"strategy": "check_program_equivalence",
                         "params": {"invariant": inv.read_text(encoding="utf-8")}}
                for i, inv in enumerate(use.invariants)}
            names = ", ".join(inv.name for inv in use.invariants)
            suggestion["note"] = ("Equivalence example: both programs are loaded, and Compare checks them for every "
                                  f"input. The loops use the invariants {names} (one per loop, in textual order).")
        elif use.command == "check_equality" and use.other is not None:
            name = self._relative(use.other)
            if use.invariants:
                invariant = use.invariants[0].read_text(encoding="utf-8")
                suggestion["decisions"] = {"0": {"strategy": "check_program_equivalence",
                                                 "params": {"invariant": invariant}}}
                suggestion["note"] = (f"Equivalence example: both programs are loaded ({name} is the second), "
                                      "and Compare checks them for every input. The loop uses the second "
                                      "program as its invariant.")
            else:
                suggestion["note"] = (f"Equivalence example: both programs are loaded ({name} is the second), "
                                      "and Compare checks them for every input.")
        elif use.command == "invariant_synthesis":
            suggestion["note"] = "Occupation invariant synthesis (rational_function_enumeration)."
        elif use.command == "linear_program_search":
            suggestion["note"] = ("Linear program search: a lower and an upper bound from a finite occupation "
                                  "subinvariant and an occupation superinvariant.")
        if not suggestion["decisions"]:
            suggestion["decisions"] = {key: dict(value) if isinstance(value, dict) else value
                                       for key, value in use.decisions.items()}
        suggestion["input_distribution"] = use.input
        if use.known_issue:
            suggestion["note"] = (suggestion["note"] + " Marked as skipped in the test suite (known issue)."
                                  ).strip()
        return suggestion
