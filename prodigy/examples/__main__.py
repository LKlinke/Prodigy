"""
``python -m prodigy.examples``: the example catalog on the command line (``docs/source/examples.md``).

    python -m prodigy.examples list [--task T] [--suite S] [--tag T] [--root DIR]
    python -m prodigy.examples show ID [--root DIR]      # a program or a use, with the command line of each use
    python -m prodigy.examples check [--root DIR]        # schema and reference errors; exit code 1 if any
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import List, Optional

from prodigy.examples import schema
from prodigy.examples.catalog import Catalog, default_root
from prodigy.examples.model import CatalogError, ExampleProgram, Use


def command_line(use: Use, root: Path) -> str:
    """The ``prodigy`` command that runs ``use`` (relative to the folder above ``root``)."""
    base = root.parent

    def rel(path: Path) -> str:
        return path.relative_to(base).as_posix() if base in path.parents else str(path)

    words = ["prodigy", schema.COMMANDS[use.task], rel(use.program.path)]
    if use.other is not None and use.task in ("equivalence", "parameter_synthesis"):
        words = ["prodigy", "check_equality", rel(use.program.path), rel(use.other)]
    elif use.input:
        words.append(repr(use.input))
    if use.template:
        words += ["--invariant", repr(use.template)]
    if use.decisions and use.task in ("inference", "bounds", "independence"):
        words[1:2] = ["analyze"]
        for key, spec in use.decisions.items():
            name = spec if isinstance(spec, str) else str(spec.get("strategy"))
            words += ["--loop", f"{key}={name}" if key != "*" else name]
    return " ".join(words)


def _show_program(program: ExampleProgram, root: Path) -> None:
    print(f"{program.id}: {program.title}  ({program.path.relative_to(root).as_posix()})")
    if program.tags:
        print(f"  tags: {', '.join(sorted(program.tags))}")
    for item in program.provenance:
        print(f"  provenance: {item}")
    if program.variant_of:
        print(f"  variant of {program.variant_of.program}: {program.variant_of.difference}")
    for use in program.uses:
        _show_use(use, root)


def _show_use(use: Use, root: Path) -> None:
    print(f"  use {use.id}: {use.task}{' (known issue: ' + use.known_issue + ')' if use.known_issue else ''}")
    print(f"    {command_line(use, root)}")
    if use.expect:
        print(f"    recorded on main: {', '.join(f'{k} {v}' for k, v in sorted(use.expect.items()))}")
    if use.suites:
        print(f"    suites: {', '.join(sorted(use.suites))}")


def main(argv: Optional[List[str]] = None) -> int:
    summary = __doc__.split("\n\n", maxsplit=1)[0]
    parser = argparse.ArgumentParser(prog="python -m prodigy.examples", description=summary)
    parser.add_argument("action", choices=["list", "show", "check"])
    parser.add_argument("id", nargs="?")
    parser.add_argument("--root", type=Path, default=None)
    parser.add_argument("--task")
    parser.add_argument("--suite")
    parser.add_argument("--tag")
    args = parser.parse_args(argv)
    root = args.root or default_root()
    if root is None:
        print("no pgfexamples folder found; give --root", file=sys.stderr)
        return 2
    catalog = Catalog.load(root)
    if args.action == "check":
        for problem in catalog.problems:
            print(problem)
        return 1 if catalog.problems else 0
    if args.action == "list":
        for use in catalog.uses(task=args.task, suite=args.suite, tag=args.tag):
            print(f"{use.id:50} {use.task:20} {use.program.path.relative_to(catalog.root).as_posix()}")
        return 0
    if not args.id:
        parser.error("show needs an id")
    try:
        if "/" in args.id and args.id.rpartition("/")[0] in {p.id for p in catalog.programs}:
            _show_use(catalog.use(args.id), catalog.root)
        else:
            _show_program(catalog.program(args.id), catalog.root)
    except CatalogError as exc:
        print(exc, file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
