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

PENDING_MERGE = {
    # copy -> kept file; merged in part 2 of #561 (the move into families), with the copy's use moved to the kept
    # program. Identical programs:
    "lower_bounds/exact/faulty_decrement.ppy": "invariant_synthesis/faulty_decrement.ppy",
    "lower_bounds/exact/modulo_geometric.ppy": "invariant_synthesis/modulo_geometric.ppy",
    "lower_bounds/exact/nontermination.ppy": "invariant_synthesis/nontermination.ppy",
    "lower_bounds/exact/random_walk.ppy": "invariant_synthesis/random_walk.ppy",
    "lower_bounds/exact/random_walk_counter.ppy": "invariant_synthesis/random_walk_counter.ppy",
    "lower_bounds/exact/subdist_enter.ppy": "invariant_synthesis/subdist_enter.ppy",
    "lower_bounds/exact/thirds_geometric.ppy": "invariant_synthesis/thirds_geometric.ppy",
    "template_parameter_synthesis/ky_die_parameter.ppy": "equivalence/loopy/ky_die.ppy",
    "template_parameter_synthesis/invariants/geometric_observe_parameter_invariant.ppy":
        "equivalence/loopy/invariants/geometric_observe_invariant.ppy",
    "template_parameter_synthesis/invariants/random_walk_parameter_invariant.ppy":
        "equivalence/loopy/invariants/random_walk_invariant.ppy",
    "template_parameter_synthesis/invariants/negative_binomial_reversed_parameter_invariant.ppy":
        "template_parameter_synthesis/invariants/negative_binomial_parameter_invariant.ppy",
    # identical up to renaming:
    "equivalence/loopy/running_paper_example.ppy": "equivalence/loopy/n_geometric.ppy",
}
"""Copies that part 2 merges. The test fails for a copy that is not listed, and for a listed pair that differs."""

PENDING_MERGE_BY_TEXT = {
    # merged in part 2 as well, but their texts differ, so the normal form does not see them (the inventory of #561):
    # copies up to output statements (the version with them is kept) and semantic copies (the version with the
    # most uses is kept)
    "invariant_synthesis/cond_and.ppy": "equivalence/loopy/condand.ppy",
    "independence/fuzzy_or.ppy": "inference/loop_free/fuzzy_or.ppy",
    "invariant_synthesis/fast_dice_roller.ppy": "lower_bounds/exact/fast_dice_roller.ppy",
    "lower_bounds/exact/escape_counter.ppy": "lower_bounds/sandwich/escape_counter.ppy",
    "invariant_synthesis/geometric.ppy": "lower_bounds/exact/geometric.ppy",
    "invariant_synthesis/geometric_counter.ppy": "lower_bounds/exact/geometric_counter.ppy",
    "inference/loopy/skip_random_walk.ppy": "invariant_synthesis/random_walk_counter.ppy",
    "template_parameter_synthesis/bit_flip_conditioning_parameter.ppy": "equivalence/loopy/bit_flip_conditioning.ppy",
    "equivalence/loopy/invariants/running_paper_example_invariant.ppy":
        "equivalence/loopy/invariants/n_geometric_invariant.ppy",
}

COMPANION_VARIANTS = {
    frozenset({"equivalence/loopy/invariants/random_walk_invariant.ppy",
               "equivalence/loopy/invariants/sequential_loops_invariant2.ppy"}):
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
        groups[normal_form(path.read_text(encoding="utf-8"))].add(PENDING_MERGE.get(name, name))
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


@pytest.mark.parametrize("copy, kept", sorted(PENDING_MERGE.items()))
def test_a_pending_merge_is_a_copy(copy, kept):
    assert normal_form((ROOT / copy).read_text()) == normal_form((ROOT / kept).read_text())


@pytest.mark.parametrize("copy, kept", sorted(PENDING_MERGE_BY_TEXT.items()))
def test_a_pending_merge_by_text_exists(copy, kept):
    assert (ROOT / copy).is_file() and (ROOT / kept).is_file()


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


def _library(catalog: Catalog) -> dict:
    library = ExampleLibrary(ROOT)
    library._catalog = catalog  # pylint: disable=protected-access
    out = {}
    for entry in library.list():
        data = library.load(entry["id"])
        key = _relative(library._entries()[entry["id"]].program.path)  # pylint: disable=protected-access
        out[key] = ({k: entry[k] for k in ("title", "category", "category_title", "command", "known_issue")},
                    data["source"], data["suggestion"], (data.get("other") or {}).get("source"))
    return out


def test_the_gui_library_is_the_one_the_first_lines_describe():
    """While the first lines exist, the catalog gives the GUI the same examples, categories and setups."""
    assert _library(CATALOG) == _library(Catalog.from_first_lines(ROOT))


def test_no_test_names_a_path_into_pgfexamples():
    """Tests reach the examples through the catalog (``tests/examples/catalog.py``)."""
    tests = Path(__file__).resolve().parents[1]
    offenders = [str(p.relative_to(tests)) for p in tests.rglob("*.py")
                 if p != Path(__file__).resolve() and "pgfexamples/" in p.read_text(encoding="utf-8")]
    assert not offenders
