"""
The example catalog of ``pgfexamples`` (#561, ``docs/source/examples.md``): every program once, every reference
resolved, no two files with the same program, and the GUI library unchanged.
"""
import itertools
import re
from collections import defaultdict
from pathlib import Path

import pytest

from prodigy.examples import Catalog
from prodigy.examples.identity import normal_form
from prodigy.examples.legacy import count_loops
from prodigy.web.examples import ExampleLibrary

ROOT = Path(__file__).resolve().parents[2] / "pgfexamples"
CATALOG = Catalog.load(ROOT)

COMPANION_VARIANTS = {
    frozenset({"random_walk/random_walk_steps.invariant.ppy", "control_flow/sequential_loops.invariant2.ppy"}):
        "the invariants of two programs, which must name their variables (s and m)",
}
"""Companions with the same program up to renaming, kept on purpose."""


def _relative(path: Path) -> str:
    return path.relative_to(ROOT).as_posix()


def test_the_catalog_has_no_problems():
    assert not CATALOG.legacy
    assert not CATALOG.problems, CATALOG.problems


def test_every_program_file_is_in_the_catalog_once():
    files = sorted(p.resolve() for p in ROOT.rglob("*.ppy"))
    assert set(files) == set(CATALOG.files()), "a .ppy that is neither a program with a sidecar nor a companion"
    programs = [p.path for p in CATALOG.programs]
    assert len(programs) == len(set(programs))
    assert all(p.sidecar is not None for p in CATALOG.programs), "a program read by the first-line rules"
    companions = {p for program in CATALOG.programs for use in program.uses for p in (use.other, *use.invariants)
                  if p is not None}
    assert not companions & set(programs), "a program is also a companion"


def test_no_two_files_contain_the_same_program():
    variants = {frozenset({p.id, p.variant_of.program}) for p in CATALOG.programs if p.variant_of}
    ids = {p.path: p.id for p in CATALOG.programs}
    groups = defaultdict(set)
    for path in CATALOG.files():
        name = _relative(path)
        groups[normal_form(path.read_text(encoding="utf-8"))].add(name)
    unexplained = []
    for members in groups.values():
        for a, b in itertools.combinations(sorted(members), 2):
            pair = frozenset({a, b})
            if pair in COMPANION_VARIANTS:
                continue
            if frozenset({ids.get(ROOT / a), ids.get(ROOT / b)}) in variants:
                continue
            unexplained.append(f"{a} and {b}")
    assert not unexplained, "the same program twice (merge them or state the variant): " + "; ".join(unexplained)


def test_files_are_named_by_their_program():
    """A program is ``<family>/<id>.ppy``; a companion is named after a program and its role:
    ``<id>.invariant.ppy``, ``<id>.invariant1.ppy`` (one per loop), ``<id>.template.ppy``, ``<id>.other.ppy``."""
    assert all(p.path.stem == p.id for p in CATALOG.programs)
    # one folder level, the family; hard_distributions has its classes below it
    assert all(len(p.path.relative_to(ROOT).parts) == (3 if p.path.parts[-3] == "hard_distributions" else 2)
               for p in CATALOG.programs)
    names = [path.name for path in CATALOG.files()]
    assert len(names) == len(set(names)), "a file name twice: the id must not depend on the folder"
    ids = {p.id for p in CATALOG.programs}
    for path in set(CATALOG.files()) - {p.path for p in CATALOG.programs}:
        program, _, role = path.name.removesuffix(".ppy").rpartition(".")
        assert program in ids and re.fullmatch(r"invariant\d*|template|other", role), path.name


@pytest.mark.parametrize("program", CATALOG.programs, ids=lambda p: p.id)
def test_computed_tags_agree_with_the_program(program):
    source = program.source()
    assert ("loopy" in program.tags) == bool(count_loops(source))
    assert ("loop_free" in program.tags) == (not count_loops(source))
    assert ("conditioning" in program.tags) == bool(re.search(r"\bobserve\s*\(", source))
    assert ("parameters" in program.tags) == bool(re.search(r"^\s*param\s", source, re.M))


def test_every_variant_names_a_program_of_the_catalog():
    ids = {p.id for p in CATALOG.programs}
    assert all(p.variant_of.program in ids for p in CATALOG.programs if p.variant_of)


LOOP = "x: nat;\nwhile (x > 0) {\n    {x = x - 1;} [1/2] {skip;}\n}\n"
TWO_LOOPS = LOOP + "while (x > 1) {\n    {x = x - 1;} [1/2] {skip;}\n}\n"


def _write(root: Path, files: dict) -> None:
    for name, text in files.items():
        (root / name).parent.mkdir(parents=True, exist_ok=True)
        (root / name).write_text(text, encoding="utf-8")


def test_the_first_line_rules_read_a_folder_without_sidecars(tmp_path):
    """A user's folder (``prodigy web --examples DIR``) is read as before the catalog: the first line says how a
    program is run, the file names tell the companions apart (:mod:`prodigy.examples.legacy`)."""
    _write(tmp_path, {
        "main.ppy": '# main main.ppy "1/2*x + 1/2"\nx: nat;\n',
        "plain.ppy": "# an ordinary comment\n" + LOOP,
        "equivalence/loop_free/pair.ppy": "# check_equality equivalence/loop_free/pair.ppy "
                                          "equivalence/loop_free/pair2.ppy\nx: nat;\n",
        "equivalence/loop_free/pair2.ppy": "x: nat;\n",
        "equivalence/loopy/walk.ppy": "# check_equality equivalence/loopy/walk.ppy "
                                      "equivalence/loopy/invariants/walk_invariant.ppy\n" + LOOP,
        "equivalence/loopy/invariants/walk_invariant.ppy": "x: nat;\n",
        "equivalence/loopy/twice.ppy": "# check_equality equivalence/loopy/twice.ppy\n" + TWO_LOOPS,
        "equivalence/loopy/invariants/twice_invariant1.ppy": "x: nat;\n",
        "equivalence/loopy/invariants/twice_invariant2.ppy": "x: nat;\n",
        "synthesis.ppy": "# invariant_synthesis synthesis.ppy --invariant (a+x)/(1-b*x)\n" + LOOP,
        "sandwich.ppy": "# evt_sandwich sandwich.ppy\n" + LOOP,
        "skipped.ppy": "# skip\nx: nat;\n",
        "skip_named.ppy": "x: nat;\n",
    })
    catalog = Catalog.load(tmp_path)
    assert catalog.legacy and not catalog.problems
    uses = {program.id: program.uses[0] for program in catalog.programs}
    assert sorted(uses) == ["equivalence/loop_free/pair", "equivalence/loopy/twice", "equivalence/loopy/walk",
                            "main", "plain", "sandwich", "skip_named", "skipped", "synthesis"]
    assert uses["main"].input == "1/2*x + 1/2" and not uses["main"].decisions
    assert uses["plain"].decisions == {"*": {"strategy": "iterate", "params": {"iterations": 25}}}
    pair = uses["equivalence/loop_free/pair"]
    assert (pair.task, pair.other, pair.invariants) == \
        ("equivalence", (tmp_path / "equivalence/loop_free/pair2.ppy").resolve(), ())
    walk = uses["equivalence/loopy/walk"]
    invariant = (tmp_path / "equivalence/loopy/invariants/walk_invariant.ppy").resolve()
    assert (walk.task, walk.other, walk.invariants) == ("equivalence", invariant, (invariant,))
    assert [p.name for p in uses["equivalence/loopy/twice"].invariants] == ["twice_invariant1.ppy",
                                                                           "twice_invariant2.ppy"]
    synthesis = uses["synthesis"]
    assert synthesis.template == "(a+x)/(1-b*x)"
    assert synthesis.decisions == {"*": {"strategy": "rational_function_enumeration", "params": {}}}
    assert uses["sandwich"].decisions == {"*": {"strategy": "linear_program_search", "params": {}}}
    assert uses["skipped"].known_issue and uses["skip_named"].known_issue and not uses["main"].known_issue
    assert {e.id for e in ExampleLibrary(tmp_path).examples} == {f"{i}.ppy" for i in uses}


def test_a_program_without_sidecar_in_a_catalog_folder_is_read_by_its_first_line(tmp_path):
    _write(tmp_path, {"kept.ppy": "x: nat;\n", "kept.toml": 'schema = 1\nid = "kept"\n[uses.inference]\n'
                      'task = "inference"\nsuites = ["gui"]\n', "loose.ppy": "# skip\nx: nat;\n"})
    catalog = Catalog.load(tmp_path)
    assert not catalog.legacy and not catalog.problems
    assert catalog.program("kept").sidecar is not None
    assert catalog.program("loose").sidecar is None and catalog.program("loose").uses[0].known_issue


def test_no_test_names_a_path_into_pgfexamples():
    """Tests reach the examples through the catalog (``tests/examples/catalog.py``)."""
    tests = Path(__file__).resolve().parents[1]
    offenders = [str(p.relative_to(tests)) for p in tests.rglob("*.py")
                 if p != Path(__file__).resolve() and "pgfexamples/" in p.read_text(encoding="utf-8")]
    assert not offenders
