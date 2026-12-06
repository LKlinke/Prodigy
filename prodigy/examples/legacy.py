"""
The first-line rules for a folder of examples without sidecars (``prodigy web --examples DIR``).

Before the catalog, the first line of an example said how it is run, e.g.
``# check_equality prog.ppy invariants/prog_invariant.ppy``, and file names told the companions apart:
``invariants/<name>_invariant.ppy`` (``…_invariant1.ppy``, ``…2.ppy`` for one invariant per loop), ``<name>2.ppy``
for the second program of a loop-free equivalence in a folder ``equivalence/…/loop_free``, ``# skip`` or a ``skip_``
prefix for a known issue. :func:`scan` reads the programs of such a folder
(:meth:`~prodigy.examples.catalog.Catalog.from_first_lines`), one use per program, whose category is the
program's folder. The sidecars of ``pgfexamples`` were written from these
rules (#561), and ``tests/examples/test_catalog.py`` checks that the GUI library they give is the same.

``.pgcl`` files are not listed (the syntax was removed in v0.6.0).
"""
from __future__ import annotations

import shlex
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

from prodigy.examples.model import DecisionSpec, ExampleProgram, Use, title_from_stem

EXTENSIONS = (".ppy",)
"""File extensions of example programs."""

COMMANDS = {"main", "skip", "check_equality", "invariant_synthesis", "independent_vars", "evt_sandwich"}
"""The commands a first line may name (``evt_sandwich`` is the old name of ``linear_program_search``, as such
folders write it)."""

_TASKS = {"main": "inference", "skip": "inference", "check_equality": "equivalence",
          "invariant_synthesis": "invariant_synthesis", "independent_vars": "independence",
          "evt_sandwich": "bounds"}

KNOWN_ISSUE = "marked as skipped by its first line or its name"
"""The ``known_issue`` of a program marked ``# skip`` or ``skip_…`` (the reason is not recorded there)."""


def command_words(first_line: str) -> List[str]:
    """The command in the first line of an example (``# check_equality prog.ppy inv.ppy``), or no
    words if the first line is an ordinary comment."""
    if not first_line.startswith("#"):
        return []
    text = first_line.lstrip("#").strip()
    if text.split(" ", 1)[0] not in COMMANDS:
        return []
    try:
        return shlex.split(text)
    except ValueError:  # e.g. an unmatched quote
        return text.split()


def is_companion(relative: Path) -> bool:
    """An invariant, or the second program of a loop-free equivalence: not listed as an example."""
    parts = list(relative.parts[:-1])
    return "invariants" in parts or ("loop_free" in parts and "equivalence" in parts and relative.stem.endswith("2"))


def count_loops(source: str) -> int:
    """The number of loops of a program; 0 if it does not parse."""
    # pylint: disable=import-outside-toplevel  # parsing is needed only for the suggested setup
    from prodigy.language import parse_program
    from prodigy.language.outline import outline
    try:
        return len(outline(parse_program(source)).loops)
    except Exception:  # pylint: disable=broad-except  # a program that does not parse gets no setup
        return 0


def resolve_argument(root: Path, arg: str) -> Optional[Path]:
    """A path of a first line: relative to the folder or to its parent (``pgfexamples/...``)."""
    for base in (root, root.parent):
        candidate = (base / arg).resolve()
        if candidate.is_file() and root in candidate.parents:
            return candidate
    return None


def numbered_invariants(path: Path) -> Tuple[Path, ...]:
    """``invariants/<name>_invariant1.ppy`` … (one per loop, in textual order), if the first exists."""
    files: List[Path] = []
    while (candidate := path.parent / "invariants" / f"{path.stem}_invariant{len(files) + 1}{path.suffix}").is_file():
        files.append(candidate.resolve())
    return tuple(files)


def _split_arguments(command: str, args: List[str]) -> Tuple[Optional[str], Optional[str], List[str]]:
    """The input distribution, the ``--invariant`` template and the other positional arguments."""
    template = None
    positional = []
    words = iter(args)
    for word in words:
        if word == "--invariant":
            template = next(words, None)
        elif not word.startswith("-"):
            positional.append(word)
    if command == "check_equality":
        return None, template, positional
    return (positional[0] if positional else None), template, positional[1:]


def use_from_first_line(root: Path, path: Path, source: str, program: ExampleProgram) -> Use:
    """The use a first line describes, with the setup the GUI suggested for it."""
    relative = path.relative_to(root)
    first = source.split("\n", 1)[0].strip()
    words = command_words(first)
    command = words[0] if words else "main"
    known_issue = KNOWN_ISSUE if command == "skip" or path.stem.startswith("skip_") else ""
    input_distribution, template, positional = _split_arguments(command, words[2:])
    loops = count_loops(source)
    other = resolve_argument(root, positional[0]) if command == "check_equality" and positional else None
    invariants: Tuple[Path, ...] = ()
    decisions: Dict[str, DecisionSpec] = {}
    if command == "check_equality":
        numbered = numbered_invariants(path)[:loops] if loops >= 2 else ()
        if len(numbered) == loops >= 2:
            invariants = numbered
        elif loops == 1 and other is not None:
            invariants = (other,)
    elif command == "invariant_synthesis":
        decisions = {"*": {"strategy": "rational_function_enumeration", "params": {}}}
    elif command == "evt_sandwich":
        decisions = {"*": {"strategy": "linear_program_search", "params": {}}}
    if loops and not decisions and not invariants:
        decisions = {"*": {"strategy": "iterate", "params": {"iterations": 25}}}
    return Use(program=program, name=_TASKS[command] if command != "skip" else "inference",
               task=_TASKS[command], decisions=decisions, input=input_distribution, other=other,
               invariants=invariants, template=template, known_issue=known_issue, suites=frozenset({"gui"}),
               gui_category=tuple(relative.parts[:-1]))


def scan(root: Path, exclude: Optional[Set[Path]] = None) -> List[ExampleProgram]:
    """The programs of ``root`` by the first-line rules, without the files in ``exclude``."""
    root = Path(root).resolve()
    exclude = exclude or set()
    programs = []
    if root.is_dir():
        for path in sorted(p for p in root.rglob("*") if p.suffix in EXTENSIONS):
            path = path.resolve()
            relative = path.relative_to(root)
            if path in exclude or is_companion(relative):
                continue
            try:
                source = path.read_text(encoding="utf-8")
            except OSError:
                continue
            program = ExampleProgram(id=relative.with_suffix("").as_posix(), path=path,
                                     title=title_from_stem(path.stem.removeprefix("skip_")))
            object.__setattr__(program, "uses", (use_from_first_line(root, path, source, program),))
            programs.append(program)
    return programs
