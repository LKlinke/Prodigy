"""Tests of benchmarks/golden.py: the reference cache, the cases near the limit and their place in the report (no
Prodigy analysis runs here)."""
import argparse
import importlib.util
import json
import sys
from pathlib import Path

import pytest

BENCHMARKS = Path(__file__).resolve().parent.parent / "benchmarks"
SPEC = importlib.util.spec_from_file_location("bench_golden", BENCHMARKS / "golden.py")
assert SPEC is not None and SPEC.loader is not None
golden = importlib.util.module_from_spec(SPEC)
sys.modules["bench_golden"] = golden
SPEC.loader.exec_module(golden)

PYTHON = "3.x test"


def case(name="walk", engine="SYMPY", source="x: nat;\nx = 1;\n", limit=60.0, case_set="auto"):
    return {"set": case_set, "name": name, "engine": engine, "kind": "analyse", "source": source,
            "decisions": {"*": "auto"}, "input": None, "limit": limit}


def key(commit="a" * 40, the_case=None, runner="runner", lock="lock"):
    return golden.cache_key(commit, the_case or case(), runner, lock, PYTHON)


def test_cache_key_follows_everything_the_output_depends_on():
    base = key()
    assert key() == base
    changed = [key(commit="b" * 40), key(the_case=case(source="x: nat;\nx = 2;\n")), key(the_case=case(limit=90.0)),
               key(the_case=case(engine="GINAC")), key(lock="lock 2"), key(runner="runner 2"),
               golden.cache_key("a" * 40, case(), "runner", "lock", "another python")]
    assert base not in changed and len(set(changed)) == len(changed)


def test_cache_key_reads_the_invariant_files(tmp_path):
    invariant = tmp_path / "inv.ppy"
    invariant.write_text("x", encoding="utf-8")
    pair = {"set": "compare", "name": "p", "engine": "SYMPY", "kind": "compare", "first": "a", "second": "b",
            "invariants": [str(invariant)], "limit": 120.0}
    before = key(the_case=pair)
    invariant.write_text("y", encoding="utf-8")
    assert key(the_case=pair) != before


def test_near_limit():
    assert golden.near_limit(48.0, 60.0)
    assert not golden.near_limit(47.9, 60.0)
    assert not golden.near_limit(None, 60.0)
    assert golden.near_limit(None, 60.0, '{"hard_timeout": 60.0}\n')
    assert golden.near_limit(1.0, 60.0, '{"hard_timeout": 60.0}\n')


def cache(tmp_path, commit="c" * 40, read=True):
    return golden.ReferenceCache(tmp_path / "cache", commit, "runner", "lock", read=read, python=PYTHON)


def test_cache_round_trip_and_timing_across_commits(tmp_path):
    first = cache(tmp_path)
    assert first.output(case()) is None and first.seconds(case()) is None
    first.store(case(), '{"status": "ok"}\n', 2.5)
    assert first.output(case()) == ('{"status": "ok"}\n', 2.5)
    assert cache(tmp_path, read=False).output(case()) is None
    later = cache(tmp_path, commit="d" * 40)
    assert later.output(case()) is None
    assert later.seconds(case()) == (2.5, "c" * 40)


def test_plan_skips_the_cases_near_the_limit(tmp_path):
    run = tmp_path / "run"
    store = cache(tmp_path)
    fast, slow, timed_out, old_slow, new = (case(name=n) for n in ("fast", "slow", "timed_out", "old_slow", "new"))
    store.store(fast, '{"status": "ok"}\n', 1.0)
    store.store(slow, '{"status": "ok"}\n', 50.0)
    store.store(timed_out, '{"hard_timeout": 60.0}\n', 60.1)
    cache(tmp_path, commit="e" * 40).store(old_slow, '{"status": "ok"}\n', 59.0)
    cases = [fast, slow, timed_out, old_slow, new]

    todo, skipped, from_cache = golden.plan(run, cases, store, full=False)
    assert [(c["name"], sides) for c, sides in todo] == [("fast", ("tree",)), ("new", ("ref", "tree"))]
    assert [e["case"] for e in skipped] == ["auto/sympy/slow", "auto/sympy/timed_out", "auto/sympy/old_slow"]
    assert skipped[0]["source"] == "cache" and skipped[2]["source"] == f"reference {'e' * 12}"
    assert from_cache == 3
    assert golden.output_path(run, fast, "ref").read_text(encoding="utf-8") == '{"status": "ok"}\n'

    todo, skipped, from_cache = golden.plan(run, cases, store, full=True)
    assert skipped == [] and from_cache == 0
    assert [(c["name"], sides) for c, sides in todo] == [("fast", ("tree",)), ("slow", ("tree",)),
                                                          ("timed_out", ("tree",)), ("old_slow", ("ref", "tree")),
                                                          ("new", ("ref", "tree"))]


def test_plan_keeps_finished_cases_and_uses_the_runs_own_times(tmp_path):
    run = tmp_path / "run"
    slow, done = case(name="slow"), case(name="done")
    for side in golden.SIDES:
        golden._write(golden.output_path(run, done, side), "{}\n")  # pylint: disable=protected-access
    golden._write(golden.output_path(run, slow, "ref"), "{}\n")  # pylint: disable=protected-access
    (run / "seconds.jsonl").write_text(json.dumps({"case": "auto/SYMPY/slow", "side": "ref", "seconds": 55.0}) + "\n",
                                       encoding="utf-8")
    todo, skipped, _ = golden.plan(run, [slow, done], cache(tmp_path), full=False)
    assert todo == [] and [(e["case"], e["source"]) for e in skipped] == [("auto/sympy/slow", "this run")]


def test_changed_cases_lose_their_outputs(tmp_path):
    run = tmp_path / "run"
    run.mkdir()
    kept, changed = case(name="kept"), case(name="changed")
    golden._drop_changed_cases(run, [kept, changed], "runner")  # pylint: disable=protected-access
    for the_case in (kept, changed):
        for side in golden.SIDES:
            golden._write(golden.output_path(run, the_case, side), "{}\n")  # pylint: disable=protected-access
    changed["source"] = "x: nat;\nx = 3;\n"
    golden._drop_changed_cases(run, [kept, changed], "runner")  # pylint: disable=protected-access
    assert all(golden.output_path(run, kept, side).is_file() for side in golden.SIDES)
    assert not any(golden.output_path(run, changed, side).is_file() for side in golden.SIDES)


def test_report_lists_the_skipped_cases(tmp_path, monkeypatch):
    monkeypatch.setattr(golden, "BUILD", tmp_path)
    run = tmp_path / "runs" / "r"
    compared, skipped = case(name="compared"), case(name="skipped")
    (run).mkdir(parents=True)
    (run / "cases.json").write_text(json.dumps([compared, skipped]), encoding="utf-8")
    meta = {"ref": "main", "ref_sha": "abc", "tree": "working tree", "tree_sha": None, "ref_cases": False,
            "skipped_near_limit": [{"case": "auto/sympy/skipped", "seconds": 60.1, "limit": 60.0,
                                    "source": "cache"}], "ref_from_cache": 2}
    (run / "meta.json").write_text(json.dumps(meta), encoding="utf-8")
    for side in golden.SIDES:
        golden._write(golden.output_path(run, compared, side), '{"status": "ok"}\n')  # pylint: disable=W0212
    golden.command_report(argparse.Namespace(run="r"))
    report = (run / "report.md").read_text(encoding="utf-8")
    assert "| `auto` | 1 / 1 (1 skipped near the limit) |" in report
    assert "## Skipped near the limit (1)" in report
    assert "- `auto/sympy/skipped`: reference 60 s of 60 s (cache)" in report
    assert "2 reference outputs came from the cache" in report

    meta.update(skipped_near_limit=[], ref_from_cache=0)
    (run / "meta.json").write_text(json.dumps(meta), encoding="utf-8")
    for side in golden.SIDES:
        golden._write(golden.output_path(run, skipped, side), '{"status": "ok"}\n')  # pylint: disable=W0212
    golden.command_report(argparse.Namespace(run="r"))
    report = (run / "report.md").read_text(encoding="utf-8")
    assert "| `auto` | 2 / 2 |" in report and "Skipped" not in report
    assert "reference outputs came from the cache" not in report


def test_select_ci_takes_fast_cases_of_every_set_on_both_engines(monkeypatch):
    monkeypatch.setattr(golden, "CI_SIZES", {"auto": 2, "leq": 1})
    cases = [case(name=n, engine=e, case_set=s) for s, names in (("auto", "abcde"), ("leq", "xy"), ("bench", "pq"))
             for n in names for e in golden.golden_cases.ENGINES]
    seconds = {f"{c['set']}/{c['engine']}/{c['name']}": 1.0 for c in cases}
    seconds["auto/GINAC/a"] = 30.0  # slow on one engine
    del seconds["leq/SYMPY/x"]  # never measured
    chosen = golden.select_ci(seconds, cases)
    assert set(chosen) == {"auto", "leq", "bench"} and len(chosen["auto"]) == 2 and chosen["leq"] == ["y"]
    assert chosen["bench"] == ["p", "q"]  # whole, whatever its times
    assert "a" not in chosen["auto"]
    assert golden.select_ci(seconds, list(reversed(cases))) == chosen


def test_ci_sample_has_every_set_in_its_size():
    sizes = golden.CI_SIZES
    assert set(golden.golden_cases.CI_CASES) == set(sizes) | set(golden.CI_WHOLE)
    assert all(len(names) <= sizes[s] for s, names in golden.golden_cases.CI_CASES.items() if s in sizes)
    assert list(golden.golden_cases.CI_CASES["bench"]) == sorted(golden.golden_cases.BENCH)


def output(analysis, total=None, status="ok", kind="exact"):
    """An analysis output with its times."""
    timing = {"analysis": analysis} if total is None else {"analysis": analysis, "total": total}
    return {"status": status, "bounds": {"kind": kind}, "timing": timing}


def test_times_of_analyses_and_ai():
    assert golden.times("analyse", output(1.5, 2.0)) == {"analysis": 1.5, "total": 2.0}
    assert golden.times("ai", {"result": output(0.5)}) == {"analysis": 0.5}
    assert golden.times("analyse", {"hard_timeout": 60}) == {}
    assert golden.times("leq", {"value": True}) == {}


def test_timing_regression_rule():
    regression = golden.timing_regression
    assert regression("analyse", output(1.0), output(2.9)) is None  # under three times
    assert "analysis time 3.10 s, 3.1×" in regression("analyse", output(1.0), output(3.1))
    assert regression("analyse", output(0.1), output(0.9)) is None  # 9× but under one second
    assert regression("analyse", output(1.0), output(3.1), scale=1.5) is None  # this runner is slower
    assert "total time" in regression("analyse", output(1.0, 1.1), output(1.0, 4.0))
    assert regression("analyse", output(1.0), output(1.0), threshold=2.0, min_seconds=0.5) is None
    timed_out = {"hard_timeout": 60.0}
    assert regression("analyse", output(1.0), timed_out) is None  # a difference of the outputs, not of times
    assert regression("analyse", output(1.0), timed_out, status=True) == "status timeout (reference exact)"


def test_cached_reference_times_are_scaled_by_the_calibration(tmp_path):
    run = tmp_path / "run"
    store = golden.ReferenceCache(tmp_path / "cache", "c" * 40, "runner", "lock", python=PYTHON, calibration=0.2)
    store.store(case(), json.dumps(output(1.0)), 3.0)
    golden.plan(run, [case()], store, full=True)
    meta = {"calibration": 0.3}
    assert golden._scale(run, case(), meta) == pytest.approx(1.5)  # pylint: disable=protected-access
    golden._write(golden.output_path(run, case(), "tree"), json.dumps(output(3.2)))  # pylint: disable=W0212
    lines = golden.timing_section(run, [case()], meta)
    assert "## Time regressions (0)" in lines  # 3.2 s against 1.5 s scaled
    run_side = golden.output_path(run, case(), "ref")
    golden.calibration_path(run_side).unlink()
    assert golden._scale(run, case(), meta) == 1.0  # pylint: disable=protected-access
    assert "## Time regressions (1)" in golden.timing_section(run, [case()], meta)


def test_bench_table_in_the_report(tmp_path):
    run = tmp_path / "run"
    bench = case(name="st_petersburg", case_set="bench")
    golden._write(golden.output_path(run, bench, "ref"), json.dumps(output(0.3)))  # pylint: disable=W0212
    golden._write(golden.output_path(run, bench, "tree"), json.dumps(output(0.4)))  # pylint: disable=W0212
    lines = golden.timing_section(run, [bench], {"calibration": 0.1})
    assert "### The set `bench`" in lines and "| `st_petersburg` | 0.40 (0.30) |" in lines


def test_cache_key_reads_the_files_a_case_names(tmp_path):
    invariant = tmp_path / "inv.ppy"
    invariant.write_text("x", encoding="utf-8")
    with_file = case()
    with_file.update(decisions={"0": f"invariant:invariant-file={invariant}"}, files=[str(invariant)])
    before = key(the_case=with_file)
    invariant.write_text("y", encoding="utf-8")
    assert key(the_case=with_file) != before
    # the file by its content: the same text names it in every worktree (by its path in the repository)
    assert f"{invariant}@" in golden.case_identity(with_file)


def test_the_cache_is_shared_by_the_worktrees(tmp_path):
    import subprocess  # pylint: disable=import-outside-toplevel
    main = tmp_path / "main"
    main.mkdir()
    git = ["git", "-c", "user.name=t", "-c", "user.email=t@t", "-c", "commit.gpgsign=false"]
    subprocess.run(git + ["init", "-q"], cwd=main, check=True, timeout=60)
    subprocess.run(git + ["commit", "-q", "--allow-empty", "-m", "x"], cwd=main, check=True, timeout=60)
    subprocess.run(git + ["worktree", "add", "-q", str(tmp_path / "other")], cwd=main, check=True, timeout=60)
    expected = main.resolve() / "build" / "golden" / "cache"
    assert golden.shared_cache(main).resolve() == expected
    assert golden.shared_cache(tmp_path / "other").resolve() == expected
    outside = tmp_path / "plain"
    outside.mkdir()
    assert golden.shared_cache(outside) == outside / "build" / "golden" / "cache"  # no repository: its own


def test_writes_are_atomic(tmp_path, monkeypatch):
    target = tmp_path / "a" / "x.json"
    golden._write(target, "first\n")  # pylint: disable=protected-access
    seen = []
    real_replace = Path.replace

    def replace(self, other):
        seen.append(Path(other).read_text(encoding="utf-8"))  # the old file is whole until the rename
        return real_replace(self, other)

    monkeypatch.setattr(Path, "replace", replace)
    golden._write(target, "second\n")  # pylint: disable=protected-access
    assert seen == ["first\n"] and target.read_text(encoding="utf-8") == "second\n"
    assert [p.name for p in target.parent.iterdir()] == ["x.json"]  # no temporary file left


def test_cached_outputs_name_the_checkout_of_the_reader(tmp_path, monkeypatch):
    store = golden.ReferenceCache(tmp_path / "cache", "c" * 40, "runner", "lock", python=PYTHON)
    monkeypatch.setattr(golden, "ROOT", Path("/worktree/one"))
    store.store(case(), '{"invariant_file": "/worktree/one/invariants/a.ppy"}\n', 1.0)
    monkeypatch.setattr(golden, "ROOT", Path("/worktree/two"))
    assert store.output(case())[0] == '{"invariant_file": "/worktree/two/invariants/a.ppy"}\n'


def test_output_rename_replaces_substrings_in_order_and_whole_values_by_context():
    """``--output-rename`` (#572): ``[old, new]`` replaces substrings in strings and keys, in order; ``[old, new,
    context]`` replaces only a whole value equal to ``old`` in a dict with the values of ``context``, and an empty
    context matches every dict but never a substring."""
    pairs = [("Park", "second_order", {"type": "invariant"}), ("Park", "superinvariant", {}),
             ("Park's lemma", "Superinvariant", {}), ("(Park's lemma)", "(by a superinvariant)", None),
             ("nonneg(I)", "non_negative(I)", None)]
    reference = {"certificates": [{"type": "invariant", "rule": "Park"}, {"type": "evt_invariant", "rule": "Park"}],
                 "checks": [{"label": "Park's lemma"}],
                 "messages": ["Upper bound (Park's lemma); no Parking"], "nonneg(I)": ["nonneg(I) holds"]}
    assert golden.renamed(reference, pairs) == {
        "certificates": [{"type": "invariant", "rule": "second_order"},
                         {"type": "evt_invariant", "rule": "superinvariant"}],
        "checks": [{"label": "Superinvariant"}],
        "messages": ["Upper bound (by a superinvariant); no Parking"], "non_negative(I)": ["non_negative(I) holds"]}


def test_occupation_times_are_a_result_not_a_time():
    """The exploration's ``occupation_times`` (#572 PR 5) is compared, unlike keys of times such as ``time``."""
    assert golden.mask({"occupation_times": "1", "time": 3.2, "solve_time": 1.0}) == {"occupation_times": "1"}


def test_output_rename_renames_whole_keys():
    """``[old, new, "key"]`` (#572 PR 5) renames only a dict key equal to ``old``: ``evt`` is a word of other keys and
    strings, which keep it."""
    pairs = [("evt", "occupation_times", "key"), ("max_iterations", "iterations", "key")]
    reference = {"evt": {"evt_count": 1, "max_iterations": 3}, "text": "evt", "list": [{"evt": "evt"}]}
    assert golden.renamed(reference, pairs) == {"occupation_times": {"evt_count": 1, "iterations": 3}, "text": "evt",
                                                "list": [{"occupation_times": "evt"}]}


def test_rename_files_split_into_sets_and_names():
    """``--rename`` (#572 PR 5): a flat table renames uses and case names; ``{"sets": …, "names": …}`` renames sets
    too, and the reference's cases of an old set count as those of the new one. The sets of PR 5 map to today's
    hyphenated set names (PR 6)."""
    assert golden.split_rename({"a/b": "c/d"}) == ({}, {"a/b": "c/d"})
    table = json.loads((BENCHMARKS / "renames" / "572-pr5-cases.json").read_text(encoding="utf-8"))
    sets, names = golden.split_rename(table)
    assert sets["mass_threshold"] == "iterate-threshold" and names["g_unroll"] == "g_iterate"
    sys.path.insert(0, str(BENCHMARKS))
    import golden_cases  # pylint: disable=import-outside-toplevel
    assert set(sets.values()) <= set(golden_cases.SETS) and not set(sets) & set(golden_cases.SETS)
    reference = [case("g_unroll", case_set="cases"), case("walk", case_set="mass_threshold")]
    tree = [case("g_iterate", case_set="cases", source="x: nat;\nx = 2;\n"), case("walk", case_set="iterate-threshold")]
    for ref in reference:
        ref["set"] = sets.get(ref["set"], ref["set"])
    assert golden.pair_reference_cases(tree, reference, names) == []
    assert tree[0]["ref_case"]["name"] == "g_unroll" and "ref_case" not in tree[1]


def _runner():
    spec = importlib.util.spec_from_file_location("bench_golden_runner", BENCHMARKS / "golden_runner.py")
    assert spec is not None and spec.loader is not None
    runner = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(runner)
    return runner


@pytest.mark.parametrize("new, old", [
    ("iterate:iterations=6", "unroll:iterations=6"),
    ("iterate:threshold=0.9,iterations=40", "mass_threshold:threshold=0.9,max_iterations=40"),
    ("iterate:threshold=0.99,iterations=unlimited", "mass_threshold:threshold=0.99"),
    ("rational-function-enumeration:time-limit=8", "evt_synthesis:time_limit=8"),
    ("linear-program-search", "evt_sandwich"),
    ("explore-occupation-times:iterations=12", "evt_iterate:iterations=12"),
    ("check-program-equivalence:invariant-file=/a.ppy", "invariant:invariant_file=/a.ppy"),
    ({"strategy": "check-occupation-invariant", "params": {"invariant": "x"}},
     {"strategy": "evt_invariant", "params": {"invariant": "x"}}),
    ({"strategy": "check-finite-occupation-subinvariant", "params": {"subinvariant": "x"}},
     {"strategy": "evt_subinvariant", "params": {"subinvariant": "x"}}),
    ({"strategy": "ask-language-model-for-subinvariant", "params": {"attempts": "3"}},
     {"strategy": "ai_invariant", "params": {"form": "evt_subinvariant", "attempts": "3"}}),
    ({"strategy": "ask-language-model-for-superinvariant", "params": {"attempts": "3"}},
     {"strategy": "ai_invariant", "params": {"form": "evt_invariant", "attempts": "3"}}),
    ("auto", "auto"),
])
def test_the_runner_gives_a_reference_before_the_rename_the_old_decisions(new, old):
    """The runner runs on both sides; a side from before v0.7.0 (#572) gets the decisions under their old names (the
    names of v0.6, which v0.7.0 removed without aliases)."""
    runner = _runner()
    assert runner._old_decision(new) == old  # pylint: disable=protected-access


@pytest.mark.parametrize("new, development", [
    ("rational-function-enumeration:max-degree=1,time-limit=8", "rational_function_enumeration:max_degree=1,time_limit=8"),
    ("linear-program-search", "linear_program_search"),
    ({"strategy": "check-program-equivalence", "params": {"invariant-file": "/a.ppy"}},
     {"strategy": "check_program_equivalence", "params": {"invariant_file": "/a.ppy"}}),
    ("iterate:iterations=6", "iterate:iterations=6"),
])
def test_the_runner_gives_a_reference_from_v070_development_the_underscored_names(new, development):
    """A side from v0.7.0 development (strategy and parameter names with ``_``, before decision 34) gets them so."""
    assert _runner()._underscored(new) == development  # pylint: disable=protected-access


def test_a_key_rename_can_be_limited_to_the_parameters():
    """``"key:params"`` renames a key only in a dict under ``params`` (the hyphenated parameter names of #572 PR 6),
    not the key of the same name in a certificate or an error's details."""
    pairs = [("time_limit", "time-limit", "key:params"), ("linear_program_search", "linear-program-search", None)]
    reference = {"input": {"decisions": {"0": {"strategy": "linear_program_search", "params": {"time_limit": "8"}}}},
                 "loops": [{"params": {"time_limit": "8"}, "certificates": [{"time_limit": 8}]}]}
    assert golden.renamed(reference, pairs) == {
        "input": {"decisions": {"0": {"strategy": "linear-program-search", "params": {"time-limit": "8"}}}},
        "loops": [{"params": {"time-limit": "8"}, "certificates": [{"time_limit": 8}]}]}
