"""
The golden comparison: the same cases on a reference (``main``) and on the working tree, compared byte for byte after
masking times (``docs/source/examples.md``; the comparison of #557 and #558 as a tool).

    uv run python benchmarks/golden.py run [--ref origin/main] [--tree REF] [--sets S,…|quick|ci] [--engines E,…]
                                           [-j N] [--only PATTERN] [--full] [--fresh] [--no-cache] [--cache DIR]
                                           [--reference-only] [--budget SECONDS] [--ref-cases [--rename FILE]]
                                           [--output-rename FILE]
    uv run python benchmarks/golden.py status          # progress of the last run
    uv run python benchmarks/golden.py report [--threshold 3] [--min-seconds 1]   # writes build/golden/report.md
    uv run python benchmarks/golden.py rerun [--budget SECONDS]   # every differing case again, alone, twice
    uv run python benchmarks/golden.py select-ci SECONDS.JSONL…   # draw the sample of --sets ci

``make golden`` starts ``run`` in the background and returns at once; ``make golden FULL=1`` adds ``--full``;
``make golden-status``, ``make golden-report`` and ``make golden-rerun`` follow it.

How it runs: the case list (``golden_cases.py``) is computed once, in the working tree, and stored with the program
texts, so both sides run the same input and only the code under ``prodigy/`` differs. The reference is unpacked with
``git archive`` (no worktree to clean up); ``--tree REF`` unpacks a second commit instead of using the working tree
(to reproduce an old comparison). Both sides use this ``.venv``: if ``uv.lock`` differs between them, the run stops
(``--allow-lock-difference`` goes on). Every case runs in its own process per side with a hard limit and
``PYTHONHASHSEED=0``; the two sides of a case start at the same time, ``-j N`` pairs (``2 N`` processes) at once. A
finished output is kept, so a stopped run resumes (``--fresh`` starts over); a change of the working tree's
``prodigy/`` drops the tree outputs, a change of a case's input both of its outputs.

The reference cache (:class:`ReferenceCache`; ``build/golden/cache`` of the main checkout, which all its worktrees
share, or ``--cache``/``$GOLDEN_CACHE``; written atomically, so concurrent runs are safe): a
reference output is stored by the hash of the reference commit, the case (with the invariant files it names),
``golden_runner.py``, ``uv.lock`` and the Python (:func:`cache_key`), so a later run against the same reference
runs only the tree side. ``--no-cache`` and ``--fresh`` do not read it; ``rerun`` never uses it. The default run
skips the cases *near the limit* (:data:`NEAR_LIMIT`) on both sides once their reference time is known, and the
report lists them; ``--full`` runs every case. Which PRs need ``--full`` (``make golden FULL=1``):
``docs/source/examples.md``.

Times (``make bench`` merged into this tool): the report also compares the analysis and the total time of every
analysis with the reference's (:func:`timing_regression`: over ``--threshold`` times the reference and over
``--min-seconds``; in the set ``bench`` a changed status too) and shows the table of the benchmark set ``bench``.
Each run measures a calibration workload (:func:`calibrate`); the cache stores it with every output, and reference
times from the cache are scaled by the ratio of the calibrations.

The CI runs ``--sets ci`` (``golden_cases.CI_CASES``, drawn by ``select-ci``) on every pull request, with the
reference from the Actions cache that ``--reference-only`` fills on ``main``, and ``--full`` against the last
release every week.

``--ref-cases`` builds the reference's cases in the reference too, with its own catalog and program texts, and runs
each case on the reference with its own text where the two differ: this shows what a change of the examples
themselves does (a move, merged copies). Cases are paired by set, engine and name; ``--rename FILE`` (JSON, old use
id or case name -> new one) pairs the cases of a use that moved to another program or of a renamed case. A file of
the form ``{"sets": {old: new}, "names": {old: new}}`` renames sets too: the reference builds the old sets, whose
cases count as those of the new ones (``benchmarks/renames/572-pr5-cases.json``, #572). A reference case without a
partner is listed in the report, and a tree case without one runs the tree's text on both sides.

``--output-rename FILE`` (JSON, a list of ``[old, new]`` strings) is for a PR that renames what the outputs name
(rule names in certificates and messages, #572): the pairs are replaced, in order, in every string of the masked
reference output before the comparison, so the renamed reference must be byte-identical to the tree's output. A
third element ``{key: value, …}`` replaces only a whole value equal to ``old`` in a dict with those values, the
third element ``"key"`` only a dict key equal to ``old``, and ``"key:PARENT"`` only such a key in a dict that is the
value of the key ``PARENT`` (the parameters of a decision, ``"key:params"``; :func:`renamed`). The tables are in
``benchmarks/renames/``.

How it compares: the outputs are masked (``timing``, ``traceback``, ``prodigy_version``, keys named like a time, and
the text, step and line of a time hint) and compared byte for byte. A differing output is split into its result,
certificates, messages, ``log`` (line ends only, order only, or the lines missing and new), steps and the rest. A use
with an ``expect`` in its sidecar whose outcome differs on the tree side is listed separately: the expectation is the
outcome recorded on ``main``, a hint, not a proven target.
"""
from __future__ import annotations

import argparse
import fnmatch
import hashlib
import json
import os
import platform
import re
import shutil
import subprocess
import sys
import tarfile
import tempfile
import threading
import time
import uuid
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple, Union

ROOT = Path(__file__).resolve().parent.parent
BUILD = ROOT / "build" / "golden"
LATEST = BUILD / "latest"
PROGRESS = BUILD / "progress.txt"


def shared_cache(root: Path = ROOT) -> Path:
    """The default reference cache: ``build/golden/cache`` of the main checkout (the parent of the common git
    directory), so that every worktree of the repository shares one cache; ``build/golden/cache`` of ``root`` if
    there is no git directory."""
    try:
        common = subprocess.run(["git", "rev-parse", "--path-format=absolute", "--git-common-dir"], cwd=root,
                                check=True, capture_output=True, text=True, timeout=60).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return root / "build" / "golden" / "cache"
    return Path(common).parent / "build" / "golden" / "cache"


CACHE = Path(os.environ.get("GOLDEN_CACHE") or shared_cache())
ROOT_TOKEN = "@@GOLDEN_ROOT@@"
"""Stands for the checkout in a cached output: an output may name a file of the checkout by its absolute path (an
invariant file), which differs between the worktrees that share the cache."""
SIDES = ("ref", "tree")
sys.path.insert(0, str(Path(__file__).resolve().parent))

# pylint: disable=wrong-import-position
import golden_cases  # noqa: E402

TIMING = re.compile(r"(^|_)(time|times|seconds|elapsed|duration)($|_)|_time$|^time")
"""Keys of times (the pattern of the #556–#558 scripts)."""
NOT_TIMING = {"occupation_times"}
"""Keys that match :data:`TIMING` but hold results (the exploration's occupation times, ``evt`` before v0.7.0)."""
DROPPED = {"timing", "traceback", "prodigy_version"}
TIME_HINT = {"text", "step", "line"}
RESULT_KEYS = ("status", "error", "bounds", "queries", "distribution", "warnings", "watches")
_LOCK = threading.Lock()


# ---- sides ----------------------------------------------------------------------------------------------------------

def _git(*args: str) -> str:
    return subprocess.run(["git", *args], cwd=ROOT, check=True, capture_output=True, text=True, timeout=60).stdout


def resolve(ref: str) -> str:
    return _git("rev-parse", "--short=12", f"{ref}^{{commit}}").strip()


def resolve_full(ref: str) -> str:
    return _git("rev-parse", f"{ref}^{{commit}}").strip()


def unpack(sha: str) -> Path:
    """The tree of commit ``sha`` under ``build/golden/sides/<sha>`` (unpacked once)."""
    target = BUILD / "sides" / sha
    if (target / "prodigy").is_dir():
        return target
    target.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=target.parent) as tmp:
        archive = Path(tmp) / "src.tar"
        with archive.open("wb") as handle:
            subprocess.run(["git", "archive", sha], cwd=ROOT, check=True, stdout=handle, timeout=120)
        with tarfile.open(archive) as tar:
            tar.extractall(Path(tmp) / "src", filter="data")
        shutil.rmtree(target, ignore_errors=True)
        (Path(tmp) / "src").rename(target)
    return target


def _lock_of(side: Path, sha: Optional[str]) -> str:
    return _git("show", f"{sha}:uv.lock") if sha else (side / "uv.lock").read_text(encoding="utf-8")


# ---- running --------------------------------------------------------------------------------------------------------

def _file_name(case: Dict[str, Any]) -> str:
    return str(case["name"]).replace("/", "__")


def output_path(run: Path, case: Dict[str, Any], side: str, folder: str = "out") -> Path:
    return run / folder / str(case["set"]) / str(case["engine"]).lower() / f"{_file_name(case)}.{side}.json"


def run_side(run: Path, side_root: Path, case: Dict[str, Any], target: Path) -> Tuple[str, float]:
    """One case on one side in a fresh process; writes its output (or the hard timeout) to ``target`` and returns it
    with the seconds it took."""
    env = {**os.environ, "PYTHONPATH": str(side_root), "PYTHONHASHSEED": "0"}
    limit = float(case.get("limit", 60.0))
    started = time.monotonic()
    try:
        done = subprocess.run([sys.executable, str(run / "golden_runner.py")], input=json.dumps(case), cwd=side_root,
                              env=env, capture_output=True, text=True, timeout=limit, check=False)
        text = done.stdout if done.stdout.strip() else json.dumps(
            {"crash": done.returncode, "stderr": done.stderr[-2000:]}, indent=1) + "\n"
    except subprocess.TimeoutExpired:
        text = json.dumps({"hard_timeout": limit}) + "\n"
    seconds = round(time.monotonic() - started, 2)
    _write(target, text)
    calibration_path(target).unlink(missing_ok=True)
    with _LOCK, (run / "seconds.jsonl").open("a", encoding="utf-8") as handle:
        handle.write(json.dumps({"case": f"{case['set']}/{case['engine']}/{case['name']}",
                                 "side": target.suffixes[0][1:], "seconds": seconds}) + "\n")
    return text, seconds


def calibration_path(output: Path) -> Path:
    """Next to a reference output copied from the cache: the calibration time of the run that measured it."""
    return output.with_suffix(".calibration")


def _write(target: Path, text: str) -> None:
    """``text`` to ``target`` at once: written to a temporary file of its own in the same folder, then renamed, so that
    neither a stopped run nor another process writing or reading the same file (two worktrees sharing the cache) ever
    sees a half output; of two writers of the same file, the last one wins with a whole file."""
    target.parent.mkdir(parents=True, exist_ok=True)
    partial = target.with_name(f".{target.name}.{os.getpid()}.{threading.get_ident()}.{uuid.uuid4().hex}.tmp")
    partial.write_text(text, encoding="utf-8")
    partial.replace(target)


def run_pair(run: Path, roots: Dict[str, Path], case: Dict[str, Any], folder: str = "out",
             together: bool = True, sides: Tuple[str, ...] = SIDES,
             cache: Optional[ReferenceCache] = None) -> None:
    """``case`` on ``sides`` (both: started at the same time unless ``together`` is false); a reference output of
    the main run goes into ``cache``."""
    targets = {side: output_path(run, case, side, folder) for side in sides}
    inputs = {"ref": reference_input(case), "tree": case}
    results: Dict[str, Tuple[str, float]] = {}

    def one(side: str) -> None:
        results[side] = run_side(run, roots[side], inputs[side], targets[side])

    if together and len(sides) > 1:
        threads = [threading.Thread(target=one, args=(side,)) for side in sides]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()
    else:
        for side in sides:
            one(side)
    if cache is not None and "ref" in results:
        cache.store(inputs["ref"], *results["ref"])


# ---- the reference cache and the cases near the limit ---------------------------------------------------------------

NEAR_LIMIT = 0.8
"""A case whose reference took at least this share of its limit (or hit it) is *near the limit*: the default run
skips it on both sides, ``--full`` runs it. Measured on five full runs (``seconds.jsonl``, 1242–1314 cases each):
the reference times are bimodal, 73–85 % of the cases take under a tenth of their limit and 43–52 hit it, with 15–27
cases between half the limit and 0.95 of it. At 0.8 the selection takes 44–58 cases, which cost 33–48 % of the CPU
time of both sides; 0.9 selects only 1–5 cases fewer, and 0.5 takes 13–21 more cases that finish well within their
limit for 9–11 points more. A reference time crosses 0.8 between two runs of the same case for 9 of 2358 pairs, so
the selection is stable."""


def reference_input(case: Dict[str, Any]) -> Dict[str, Any]:
    """What the reference side runs: the case, or its own text (``--ref-cases``)."""
    ref = case.get("ref_case", case)
    return ref if isinstance(ref, dict) else case


def _file_digest(path: str) -> str:
    """A file a case names (the invariants of ``compare``), by its place in the repository and its content: the key
    stays the same in another worktree and changes with the file."""
    file = Path(path)
    try:
        name = str(file.resolve().relative_to(ROOT))
    except ValueError:
        name = str(file)
    content = hashlib.sha256(file.read_bytes()).hexdigest() if file.is_file() else "missing"
    return f"{name}@{content}"


def case_identity(case: Dict[str, Any]) -> str:
    """The case as its output depends on it: its whole JSON (program text, engine, kind, limit, …) with the files it
    names replaced by their content."""
    data = {k: v for k, v in case.items() if k != "ref_case"}
    if isinstance(data.get("invariants"), list):
        data["invariants"] = [_file_digest(str(path)) for path in data["invariants"]]
    text = json.dumps(data, sort_keys=True)
    for path in data.get("files", []):
        # a file named inside the case (an invariant in a decision): by its content, not its absolute path
        text = text.replace(json.dumps(str(path))[1:-1], _file_digest(str(path)))
    return text


def environment() -> str:
    """The Python the sides run in."""
    return f"{sys.version} {platform.machine()}"


def cache_key(commit: str, case: Dict[str, Any], runner: str, lock: str, python: str) -> str:
    """The key of a reference output: the commit, the case, ``golden_runner.py``, ``uv.lock`` and the Python."""
    text = json.dumps([commit, case_identity(case), runner, lock, python])
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def timing_key(case: Dict[str, Any], python: str) -> str:
    """The key of the last known reference time of a case, on any commit (to select the cases near the limit before
    the reference of this commit has run)."""
    return hashlib.sha256(json.dumps([case_identity(case), python]).encode("utf-8")).hexdigest()


def near_limit(seconds: Optional[float], limit: float, output: Optional[str] = None) -> bool:
    """Whether a reference that took ``seconds`` (and gave ``output``, if known) is near ``limit``."""
    if output is not None and '"hard_timeout"' in output:
        return True
    return seconds is not None and seconds >= NEAR_LIMIT * limit


class ReferenceCache:
    """Reference outputs under ``build/golden/cache`` (``out/``, by :func:`cache_key`) and the last reference time of
    every case (``timing/``, by :func:`timing_key`). ``read`` false: outputs are written, not read
    (``--no-cache``, ``--fresh``); the times are still read."""

    def __init__(self, folder: Path, commit: str, runner: str, lock: str, read: bool = True,
                 python: Optional[str] = None, calibration: Optional[float] = None) -> None:
        self.folder, self.commit, self.runner, self.lock, self.read = folder, commit, runner, lock, read
        self.python = python or environment()
        self.calibration = calibration
        """The calibration time of the run that writes (:func:`calibrate`), stored with each output."""

    def _out(self, case: Dict[str, Any]) -> Path:
        key = cache_key(self.commit, case, self.runner, self.lock, self.python)
        return self.folder / "out" / key[:2] / f"{key}.json"

    def _timing(self, case: Dict[str, Any]) -> Path:
        key = timing_key(case, self.python)
        return self.folder / "timing" / key[:2] / f"{key}.json"

    def output(self, case: Dict[str, Any]) -> Optional[Tuple[str, float]]:
        """The cached reference output of ``case`` on this commit and its seconds, if reading is on."""
        path = self._out(case)
        if not self.read or not path.is_file():
            return None
        try:
            entry = json.loads(path.read_text(encoding="utf-8"))
            return str(entry["output"]).replace(ROOT_TOKEN, str(ROOT)), float(entry["seconds"])
        except (ValueError, KeyError, TypeError):
            return None

    def calibration_of(self, case: Dict[str, Any]) -> Optional[float]:
        """The calibration time of the run that measured the cached reference output of ``case``."""
        path = self._out(case)
        try:
            value = json.loads(path.read_text(encoding="utf-8")).get("calibration")
        except (OSError, ValueError):
            return None
        return float(value) if isinstance(value, (int, float)) else None

    def seconds(self, case: Dict[str, Any]) -> Optional[Tuple[float, str]]:
        """The last known reference time of ``case`` and the commit it was measured on."""
        path = self._timing(case)
        if not path.is_file():
            return None
        try:
            entry = json.loads(path.read_text(encoding="utf-8"))
            return float(entry["seconds"]), str(entry["commit"])
        except (ValueError, KeyError, TypeError):
            return None

    def store(self, case: Dict[str, Any], output: str, seconds: float) -> None:
        name = f"{case['set']}/{case['engine']}/{case['name']}"
        _write(self._out(case), json.dumps({"case": name, "commit": self.commit, "seconds": seconds,
                                            "calibration": self.calibration,
                                            "output": output.replace(str(ROOT), ROOT_TOKEN)}) + "\n")
        _write(self._timing(case), json.dumps({"case": name, "commit": self.commit, "seconds": seconds,
                                               "timeout": '"hard_timeout"' in output}) + "\n")


class Slots:
    """Processes at once: a pair takes two, a case whose reference is cached one."""

    def __init__(self, count: int) -> None:
        self.free = count
        self._condition = threading.Condition()

    def acquire(self, count: int) -> None:
        with self._condition:
            self._condition.wait_for(lambda: self.free >= count)
            self.free -= count

    def release(self, count: int) -> None:
        with self._condition:
            self.free += count
            self._condition.notify_all()


_NOT_INPUT = {"set", "name", "engine", "expect", "use", "ref_case"}


def _reference_cases(ref_root: Path, sets: List[str], engines: List[str],
                     set_renames: Optional[Dict[str, str]] = None) -> List[Dict[str, Any]]:
    """The cases as the reference builds them, with its catalog and texts (``--ref-cases``). ``set_renames`` (old set
    -> new set) lets the reference build the old set of a renamed one; its cases get the new set's name."""
    old_of = {new: old for old, new in (set_renames or {}).items()}
    sets = [old_of.get(name, name) for name in sets]
    code = ("import json, sys; sys.path.insert(0, 'benchmarks'); import golden_cases as g; "
            "sets = [s for s in json.loads(sys.argv[1]) if s in g.PROVIDERS]; "
            "open(sys.argv[3], 'w').write(json.dumps(g.build(sets, json.loads(sys.argv[2]))))")
    with tempfile.TemporaryDirectory() as folder:
        target = Path(folder) / "cases.json"
        subprocess.run([sys.executable, "-c", code, json.dumps(sets), json.dumps(engines), str(target)], cwd=ref_root,
                       env={**os.environ, "PYTHONPATH": str(ref_root), "PYTHONHASHSEED": "0"}, check=True,
                       capture_output=True, timeout=600)
        built = json.loads(target.read_text(encoding="utf-8"))
    for case in built:
        case["set"] = (set_renames or {}).get(case["set"], case["set"])
    return built


def split_rename(rename: Dict[str, Any]) -> Tuple[Dict[str, str], Dict[str, str]]:
    """(set renames, use and case renames) of a ``--rename`` file: ``{"sets": …, "names": …}``, or one flat table of
    use ids and case names."""
    if isinstance(rename.get("sets"), dict) or isinstance(rename.get("names"), dict):
        return dict(rename.get("sets") or {}), dict(rename.get("names") or {})
    return {}, dict(rename)


def pair_reference_cases(cases: List[Dict[str, Any]], reference: List[Dict[str, Any]],
                         rename: Dict[str, str]) -> List[str]:
    """Gives every case whose reference input differs its ``ref_case``; returns the reference cases without a
    partner. A case of a use (``use``, or a ``compare`` case named by its use id) is paired through ``rename``."""
    def tree_name(case: Dict[str, Any]) -> str:
        use = case.get("use")
        if isinstance(use, str) and use in rename:
            return "sug_" + rename[use].replace("/", "__")
        return rename.get(str(case["name"]), str(case["name"]))

    by_key = {(c["set"], c["engine"], tree_name(c)): c for c in reference}
    for case in cases:
        ref = by_key.pop((case["set"], case["engine"], case["name"]), None)
        if ref is not None and {k: v for k, v in ref.items() if k not in _NOT_INPUT} != \
                {k: v for k, v in case.items() if k not in _NOT_INPUT}:
            case["ref_case"] = ref
    return sorted(f"{s}/{str(e).lower()}/{c['name']}" for (s, e, _), c in by_key.items())


def _progress(text: str) -> None:
    BUILD.mkdir(parents=True, exist_ok=True)
    PROGRESS.write_text(text + "\n", encoding="utf-8")


def _roots(meta: Dict[str, Any]) -> Dict[str, Path]:
    return {"ref": Path(meta["ref_root"]), "tree": Path(meta["tree_root"])}


def _key(case: Dict[str, Any]) -> Tuple[str, str, str]:
    return str(case["set"]), str(case["engine"]), str(case["name"])


def _show(lines: Counter) -> str:
    return "; ".join(repr(line[:80]) for line in list(lines.elements())[:3])


def _tree_fingerprint(tree_sha: Optional[str]) -> str:
    """The code the tree side runs: its commit, or for the working tree the state of ``prodigy/`` (its tree in
    ``HEAD``, the diff and the untracked files), so that a change elsewhere (docs, the PR text) keeps the outputs."""
    if tree_sha:
        return tree_sha
    digest = hashlib.sha256(_git("rev-parse", "HEAD:prodigy").encode("utf-8"))
    digest.update(_git("diff", "HEAD", "--binary", "--", "prodigy").encode("utf-8"))
    for name in sorted(_git("ls-files", "--others", "--exclude-standard", "-z", "--", "prodigy").split("\0")):
        if name and (ROOT / name).is_file():
            digest.update(name.encode("utf-8") + b"\0" + (ROOT / name).read_bytes())
    return digest.hexdigest()


def _drop_tree_outputs(run: Path) -> None:
    """The tree's outputs of an earlier state of the working tree, and the reruns that used them."""
    for path in (run / "out").glob("**/*.tree.json"):
        path.unlink()
    for folder in ("rerun1", "rerun2"):
        shutil.rmtree(run / folder, ignore_errors=True)
    (run / "rerun.json").unlink(missing_ok=True)


def _drop_changed_cases(run: Path, cases: List[Dict[str, Any]], runner: str) -> None:
    """The outputs of every case whose input (or ``golden_runner.py``) changed since its outputs were made; the
    identities are kept in ``identities.json``."""
    path = run / "identities.json"
    known: Dict[str, str] = json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}
    for case in cases:
        name = f"{case['set']}/{case['engine']}/{case['name']}"
        identity = hashlib.sha256(json.dumps([case_identity(case), case_identity(reference_input(case)),
                                              runner]).encode("utf-8")).hexdigest()
        if known.get(name) not in (None, identity):
            for side in SIDES:
                output_path(run, case, side).unlink(missing_ok=True)
        known[name] = identity
    path.write_text(json.dumps(known, indent=1), encoding="utf-8")


def _measured(run: Path) -> Dict[str, float]:
    """The reference seconds this run measured itself (``seconds.jsonl``), by case."""
    path = run / "seconds.jsonl"
    found: Dict[str, float] = {}
    if path.is_file():
        for line in path.read_text(encoding="utf-8").splitlines():
            try:
                entry = json.loads(line)
            except ValueError:
                continue
            if entry.get("side") == "ref":
                found[str(entry["case"])] = float(entry["seconds"])
    return found


def plan(run: Path, cases: List[Dict[str, Any]], cache: ReferenceCache, full: bool
         ) -> Tuple[List[Tuple[Dict[str, Any], Tuple[str, ...]]], List[Dict[str, Any]], int]:
    """What to run: the cases with the sides still missing (a cached reference output is copied into the run
    first), the cases skipped near the limit (unless ``full``) and how many reference outputs came from the cache.

    A case is near the limit if its reference took at least :data:`NEAR_LIMIT` of its limit or hit it, by the first
    time known of: this run's own reference, the cached reference of this commit, the last reference of the same case
    on another commit. A case without a known time runs."""
    measured = _measured(run)
    todo: List[Tuple[Dict[str, Any], Tuple[str, ...]]] = []
    skipped: List[Dict[str, Any]] = []
    from_cache = 0
    for case in cases:
        ref_input = reference_input(case)
        ref_path, tree_path = (output_path(run, case, side) for side in SIDES)
        name = f"{case['set']}/{case['engine']}/{case['name']}"
        seconds: Optional[float] = None
        source = ""
        output: Optional[str] = None
        if ref_path.is_file():
            output = ref_path.read_text(encoding="utf-8")
            seconds, source = measured.get(name), "this run"
        else:
            cached = cache.output(ref_input)
            if cached is not None:
                output, seconds = cached
                source = "cache"
                _write(ref_path, output)
                calibration = cache.calibration_of(ref_input)
                if calibration is not None:
                    _write(calibration_path(ref_path), f"{calibration}\n")
                from_cache += 1
        if seconds is None:
            known = cache.seconds(ref_input)
            if known is not None:
                seconds, source = known[0], f"reference {known[1][:12]}"
        if ref_path.is_file() and tree_path.is_file():
            continue
        limit = float(case.get("limit", 60.0))
        if not full and near_limit(seconds, limit, output):
            skipped.append({"case": f"{case['set']}/{str(case['engine']).lower()}/{case['name']}",
                            "seconds": seconds if seconds is not None else limit, "limit": limit,
                            "source": source})
            continue
        todo.append((case, tuple(side for side, path in zip(SIDES, (ref_path, tree_path)) if not path.is_file())))
    return todo, skipped, from_cache


def _expected_seconds(cache: ReferenceCache, case: Dict[str, Any]) -> float:
    known = cache.seconds(reference_input(case))
    return known[0] if known is not None else float(case.get("limit", 60.0))


def command_run(args: argparse.Namespace) -> int:  # pylint: disable=too-many-locals
    ref_sha = resolve(args.ref)
    tree_sha = resolve(args.tree) if args.tree else None
    ref_root = unpack(ref_sha)
    tree_root = unpack(tree_sha) if tree_sha else ROOT
    lock = _lock_of(ref_root, ref_sha)
    if lock != _lock_of(tree_root, tree_sha) and not args.allow_lock_difference:
        print(f"uv.lock differs between {args.ref} and {'the working tree' if not tree_sha else args.tree}: both "
              "sides run in this .venv, so a difference would not be the code's. Merge or sync first, or give "
              "--allow-lock-difference.", file=sys.stderr)
        return 2
    sets = golden_cases.QUICK if args.sets == "quick" else tuple(golden_cases.CI_CASES) if args.sets == "ci" else \
        tuple(s for s in args.sets.split(",") if s)
    unknown = [s for s in sets if s not in golden_cases.SETS]
    if unknown:
        print(f"unknown sets {unknown}; the sets are {', '.join(golden_cases.SETS)} or quick", file=sys.stderr)
        return 2
    engines = [e.upper() for e in args.engines.split(",")] if args.engines else \
        (["SYMPY"] if args.sets == "quick" else list(golden_cases.ENGINES))
    run = BUILD / "runs" / (f"{ref_sha}..{tree_sha or 'worktree'}" + ("+ref-cases" if args.ref_cases else ""))
    if args.fresh:
        shutil.rmtree(run, ignore_errors=True)
    run.mkdir(parents=True, exist_ok=True)
    runner = Path(__file__).resolve().parent / "golden_runner.py"
    shutil.copy(runner, run / "golden_runner.py")
    cases = golden_cases.build(list(sets), engines)
    if args.sets == "ci":
        cases = [c for c in cases if c["name"] in golden_cases.CI_CASES[str(c["set"])]]
    if args.only:
        cases = [c for c in cases
                 if fnmatch.fnmatch(f"{c['set']}/{str(c['engine']).lower()}/{c['name']}", args.only)]
    only_ref: List[str] = []
    if args.ref_cases:
        rename = json.loads(Path(args.rename).read_text(encoding="utf-8")) if args.rename else {}
        (run / "rename.json").write_text(json.dumps(rename, indent=1), encoding="utf-8")
        set_renames, names = split_rename(rename)
        only_ref = pair_reference_cases(cases, _reference_cases(ref_root, list(sets), engines, set_renames), names)
        if args.only:
            only_ref = [name for name in only_ref if fnmatch.fnmatch(name, args.only)]
    output_rename = json.loads(Path(args.output_rename).read_text(encoding="utf-8")) if args.output_rename else []
    (run / "output-rename.json").write_text(json.dumps(output_rename, indent=1, ensure_ascii=False), encoding="utf-8")
    previous = json.loads((run / "meta.json").read_text(encoding="utf-8")) if (run / "meta.json").is_file() else {}
    fingerprint = _tree_fingerprint(tree_sha)
    if previous and previous.get("tree_fingerprint") != fingerprint:
        # the working tree changed since the last run into this folder: its outputs go, the reference's stay
        _drop_tree_outputs(run)
    runner_text = runner.read_text(encoding="utf-8")
    _drop_changed_cases(run, cases, runner_text)
    calibration = calibrate()
    cache = ReferenceCache(Path(args.cache), resolve_full(ref_sha), runner_text, lock,
                           read=not (args.fresh or args.no_cache), calibration=calibration)
    meta = {"ref": args.ref, "ref_sha": ref_sha, "tree": args.tree or "working tree", "tree_sha": tree_sha,
            "ref_root": str(ref_root), "tree_root": str(tree_root), "sets": list(sets), "engines": engines,
            "started": time.strftime("%Y-%m-%d %H:%M:%S"), "ref_cases": bool(args.ref_cases), "only_ref": only_ref,
            "tree_fingerprint": fingerprint, "full": bool(args.full), "calibration": calibration}
    if (run / "cases.json").is_file():
        # a run of some sets into an existing run adds to its cases: the report still covers the others
        kept = {_key(c): c for c in _cases(run)}
        kept.update({_key(c): c for c in cases})
        meta["sets"] = list(dict.fromkeys(c["set"] for c in kept.values()))
        all_cases = sorted(kept.values(), key=lambda c: (golden_cases.SETS.index(c["set"]),
                                                         golden_cases.ENGINES.index(c["engine"])))
    else:
        all_cases = cases
    (run / "cases.json").write_text(json.dumps(all_cases, indent=1), encoding="utf-8")
    todo, near, from_cache = plan(run, cases, cache, bool(args.full))
    if args.reference_only:
        # fills the cache (the CI on main): the tree side is not run
        todo = [(case, ("ref",)) for case, sides in todo if "ref" in sides]
    names = {f"{c['set']}/{str(c['engine']).lower()}/{c['name']}" for c in cases}
    meta["skipped_near_limit"] = [e for e in previous.get("skipped_near_limit", []) if e["case"] not in names] + near
    meta["ref_from_cache"] = from_cache + (previous.get("ref_from_cache", 0) if not args.fresh else 0)
    (run / "meta.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
    LATEST.parent.mkdir(parents=True, exist_ok=True)
    LATEST.write_text(str(run) + "\n", encoding="utf-8")
    roots = _roots(meta)
    # pairs (no reference time known) first, then the longest: the slowest cases do not trail at the end
    todo.sort(key=lambda item: (len(item[1]) < 2, -_expected_seconds(cache, item[0])))
    slots = Slots(2 * max(1, args.jobs))
    started = time.monotonic()
    done_before = len(cases) - len(todo) - len(near)
    finished = [done_before]
    budget_skipped: List[str] = []
    summary = (f"{from_cache} reference outputs from the cache, {len(near)} skipped near the limit"
               if not args.full else f"{from_cache} reference outputs from the cache, full")

    def work(item: Tuple[Dict[str, Any], Tuple[str, ...]]) -> None:
        case, sides = item
        name = f"{case['set']}/{case['engine'].lower()}/{case['name']}"
        if args.budget and time.monotonic() - started > args.budget:
            with _LOCK:
                budget_skipped.append(name)
            return
        slots.acquire(len(sides))
        try:
            run_pair(run, roots, case, sides=sides, cache=cache)
        finally:
            slots.release(len(sides))
        with _LOCK:
            finished[0] += 1
            _progress(f"{finished[0]} / {len(cases) - len(near)} cases, {time.monotonic() - started:.0f} s, last "
                      f"{name} ({run.name}; {summary})")

    _progress(f"{finished[0]} / {len(cases) - len(near)} cases, starting ({run.name}; {summary})")
    with ThreadPoolExecutor(max_workers=2 * max(1, args.jobs)) as pool:
        list(pool.map(work, todo))
    note = f", {len(budget_skipped)} not run (budget)" if budget_skipped else ""
    _progress(f"finished: {finished[0]} / {len(cases) - len(near)} cases in {time.monotonic() - started:.0f} s"
              f"{note} ({run.name}; {summary}); make golden-report")
    (run / "not_run.json").write_text(json.dumps(budget_skipped, indent=1), encoding="utf-8")
    print(PROGRESS.read_text(encoding="utf-8").strip())
    return 0


# ---- comparing ------------------------------------------------------------------------------------------------------

def mask(value: Any) -> Any:
    """``value`` without times: ``timing``, ``traceback``, ``prodigy_version``, keys named like a time, and the text,
    step and line of a time hint."""
    if isinstance(value, dict):
        hint = value.get("kind") == "time"
        return {k: mask(v) for k, v in value.items()
                if k not in DROPPED and (k in NOT_TIMING or not TIMING.search(k)) and not (hint and k in TIME_HINT)}
    if isinstance(value, list):
        return [mask(v) for v in value]
    return value


def load(path: Path) -> Any:
    text = path.read_text(encoding="utf-8")
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        return {"unreadable": text[:2000]}


def _collect(value: Any, keys: Iterable[str]) -> List[Any]:
    found: List[Any] = []
    wanted = set(keys)
    if isinstance(value, dict):
        for key, inner in value.items():
            if key in wanted:
                found.append(inner)
            else:
                found.extend(_collect(inner, wanted))
    elif isinstance(value, list):
        for inner in value:
            found.extend(_collect(inner, wanted))
    return found


def _analysis_parts(data: Dict[str, Any]) -> Dict[str, Any]:
    known = set(RESULT_KEYS) | {"log", "steps"}
    return {"result": {k: data.get(k) for k in RESULT_KEYS},
            "certificates": _collect(data, ("certificate", "certificates")),
            "messages": _collect(data, ("messages",)), "log": data.get("log"), "steps": data.get("steps"),
            "rest": {k: _strip_nested(v) for k, v in data.items() if k not in known}}


def _strip_nested(value: Any) -> Any:
    """``value`` without certificates and messages (they are parts of their own)."""
    if isinstance(value, dict):
        return {k: _strip_nested(v) for k, v in value.items() if k not in ("certificate", "certificates", "messages")}
    if isinstance(value, list):
        return [_strip_nested(v) for v in value]
    return value


def parts(kind: str, data: Any) -> Dict[str, Any]:
    if not isinstance(data, dict) or {"exc", "hard_timeout", "crash", "missing", "unreadable"} & set(data):
        return {"outcome": data}
    if kind == "analyse":
        return _analysis_parts(data)
    if kind == "ai":
        return {**{f"result {k}": v for k, v in _analysis_parts(data.get("result", {})).items()},
                "prompts": data.get("prompts"), "progress": data.get("progress")}
    if kind == "leq":
        return {"verdict": [data.get("value"), data.get("witness")], "reason": data.get("reason")}
    if kind in ("superinvariant", "park"):  # park: the kind before v0.7.0 (#572)
        obligations = data.get("obligations") or []
        return {"verdict": [data.get("kind"), [o[:2] for o in obligations]], "reason": [o[2:] for o in obligations]}
    return {"verdict": [data.get(k) for k in ("verdict", "relation", "answer")],
            "reason": data.get("reason"), "rest": {k: v for k, v in data.items()
                                                   if k not in ("verdict", "relation", "answer", "reason")}}


def log_kind(first: Optional[str], second: Optional[str]) -> str:
    a, b = (first or "").splitlines(), (second or "").splitlines()
    if [line.rstrip() for line in a] == [line.rstrip() for line in b]:
        return "line ends only"
    if sorted(a) == sorted(b):
        return "order only"
    missing, new = Counter(a) - Counter(b), Counter(b) - Counter(a)
    return f"{sum(missing.values())} lines missing ({_show(missing)}), {sum(new.values())} new ({_show(new)})"


def outcome(kind: str, data: Any) -> str:
    """The status of an output: ``exact``, ``lower``, ``upper``, ``unknown``, ``error``, ``not_implemented``,
    ``timeout``, ``needs_decision`` (the values of ``expect``)."""
    if not isinstance(data, dict):
        return "error"
    if "hard_timeout" in data:
        return "timeout"
    if {"exc", "crash", "unreadable", "missing"} & set(data):
        return "error"
    if kind == "ai":
        return outcome("analyse", data.get("result"))
    if kind != "analyse":
        return str(data.get("verdict", data.get("value", data.get("kind"))))
    status = data.get("status")
    if status == "ok":
        return str((data.get("bounds") or {}).get("kind", "unknown"))
    if status == "error" and (data.get("error") or {}).get("type") == "NotImplementedError":
        return "not_implemented"
    return str(status)


LINE_KEYS = {"line", "end_line"}
_LINE_TEXT = re.compile(r"\bline \d+")


def mask_lines(value: Any) -> Any:
    """``value`` without its line numbers: for a case whose texts differ only by lines above or between the
    statements (``--ref-cases``, e.g. a removed comment), so that a shift counts apart from a real difference."""
    if isinstance(value, dict):
        return {k: ("L" if k in LINE_KEYS and isinstance(v, int) else mask_lines(v)) for k, v in value.items()}
    if isinstance(value, list):
        return [mask_lines(v) for v in value]
    return _LINE_TEXT.sub("line L", value) if isinstance(value, str) else value


Rename = Tuple[str, str, Optional[Union[Dict[str, Any], str]]]


def renamed(value: Any, pairs: List[Rename], parent: Optional[str] = None) -> Any:
    """``value`` with the renames of ``pairs`` applied in order: ``(old, new, None)`` replaces the substring ``old``
    in every string and key; ``(old, new, context)`` replaces a value that equals ``old`` in a dict whose other keys
    have the values of ``context`` (a rule name that maps to two new names, by the certificate's ``type``);
    ``(old, new, "key")`` renames a dict key that equals ``old`` (a key whose name is a word of other keys and
    strings, e.g. ``evt``), ``(old, new, "key:PARENT")`` only in a dict that is the value of the key ``PARENT``
    (``parent``, e.g. the parameters of a decision)."""
    if isinstance(value, dict):
        keys = {old: new for old, new, context in pairs
                if context == "key" or (parent is not None and context == f"key:{parent}")}
        result = {keys.get(k, renamed(k, pairs)): renamed(v, pairs, k) for k, v in value.items()}
        for old, new, context in pairs:
            if isinstance(context, dict) and all(result.get(k) == v for k, v in context.items()):
                result = {k: new if v == old else v for k, v in result.items()}
        return result
    if isinstance(value, list):
        return [renamed(v, pairs, parent) for v in value]
    if isinstance(value, str):
        for old, new, context in pairs:
            if context is None:
                value = value.replace(old, new)
    return value


def _output_rename(run: Path) -> List[Rename]:
    path = run / "output-rename.json"
    return [(str(e[0]), str(e[1]), e[2] if len(e) > 2 else None) for e in load(path)] if path.is_file() else []


def compare_case(run: Path, case: Dict[str, Any], folder: str = "out") -> Optional[Dict[str, Any]]:
    """``None`` if an output is missing; else whether the masked outputs are identical, and the differing parts. The
    reference is renamed by the run's ``--output-rename`` first."""
    paths = [output_path(run, case, side, folder) for side in SIDES]
    if not all(p.is_file() for p in paths):
        return None
    ref, tree = (mask(load(p)) for p in paths)
    ref = renamed(ref, _output_rename(run))
    missing = any(isinstance(d, dict) and "missing" in d for d in (ref, tree))
    same = json.dumps(ref, indent=1) == json.dumps(tree, indent=1)
    entry: Dict[str, Any] = {"identical": same, "comparable": not missing}
    if not same:
        ref_parts, tree_parts = parts(str(case["kind"]), ref), parts(str(case["kind"]), tree)
        differing = [k for k in sorted(set(ref_parts) | set(tree_parts)) if ref_parts.get(k) != tree_parts.get(k)]
        entry["parts"] = differing
        if case["kind"] in ("leq", "superinvariant", "park") and differing == ["reason"]:
            # the reasons of the decider change with its rules: counted apart, the verdict and witness are equal
            entry["identical"], entry["reason_only"] = True, True
        elif "ref_case" in case and mask_lines(ref) == mask_lines(tree):
            # each side ran its own text, and they differ in line numbers only: counted apart
            entry["identical"], entry["lines_only"] = True, True
        for key in differing:
            if key.endswith("log") and isinstance(ref_parts.get(key), str) and isinstance(tree_parts.get(key), str):
                entry[key] = log_kind(ref_parts[key], tree_parts[key])
        entry["outcomes"] = [outcome(str(case["kind"]), d) for d in (ref, tree)]
    return entry


def _cases(run: Path) -> List[Dict[str, Any]]:
    return json.loads((run / "cases.json").read_text(encoding="utf-8"))


def _latest(args: argparse.Namespace) -> Path:
    if getattr(args, "run", None):
        return BUILD / "runs" / args.run
    if not LATEST.is_file():
        raise SystemExit("no golden run yet: make golden")
    return Path(LATEST.read_text(encoding="utf-8").strip())


def _same_output(run: Path, case: Dict[str, Any], side: str) -> Optional[bool]:
    """Whether ``side`` gave the same output in both reruns (``None`` if there are none)."""
    paths = [output_path(run, case, side, f"rerun{attempt}") for attempt in (1, 2)]
    if not all(p.is_file() for p in paths):
        return None
    first, second = (mask(load(p)) for p in paths)
    return first == second


def rerun_kind(run: Path, case: Dict[str, Any]) -> Optional[str]:
    """How a differing case behaves alone (``make golden-rerun``): *nondeterministic* (a side differs from itself),
    *load-dependent* (identical alone, both times), *stable difference* (differs both times) or *unstable*."""
    same = [compare_case(run, case, f"rerun{attempt}") for attempt in (1, 2)]
    if any(entry is None for entry in same):
        return None
    if not all(_same_output(run, case, side) for side in SIDES):
        return "nondeterministic (a side differs from itself alone)"
    identical = [bool(entry and entry["identical"]) for entry in same]
    return "load-dependent" if all(identical) else "stable difference" if not any(identical) else "unstable"


def _expectation(case: Dict[str, Any], tree: Any) -> Optional[str]:
    expect = case.get("expect") or {}
    wanted = expect.get(str(case["engine"]).lower())
    got = outcome(str(case["kind"]), tree)
    return f"expected {wanted} (recorded on main), got {got}" if wanted and wanted != got else None


THRESHOLD = 3.0
"""A tree time over this factor of the reference time (scaled by the calibration) is a regression (``make bench``'s
rule, which the golden comparison took over)."""
MIN_SECONDS = 1.0
"""Times below this are never a regression: the noise of short runs."""


def calibrate(repetitions: int = 5) -> float:
    """The fastest of ``repetitions`` runs of a fixed workload of Python and SymPy (seconds): the reference times of
    another run (the cache, another runner) are scaled by the ratio of the calibrations before they are compared."""
    import sympy  # pylint: disable=import-outside-toplevel
    x, y = sympy.symbols("x y")
    best = float("inf")
    for _ in range(repetitions):
        start = time.perf_counter()
        sympy.core.cache.clear_cache()
        expression = sympy.expand((1 + x + y) ** 14 * (1 - x / 2) ** 8)
        sympy.factor(expression)
        sympy.cancel(((x ** 8 - 1) / (x - 1) + y / (1 - x / 2)) * (1 - x))
        sum(i * i % 7 for i in range(500_000))
        best = min(best, time.perf_counter() - start)
    return round(best, 4)


def times(kind: str, data: Any) -> Dict[str, float]:
    """The analysis time (without the start of the process and the imports) and the total time (with the result
    summary and the coefficient tables) of an output, where it has them."""
    if kind == "ai" and isinstance(data, dict):
        data = data.get("result")
    timing = data.get("timing") if isinstance(data, dict) else None
    if not isinstance(timing, dict):
        return {}
    return {key: float(timing[key]) for key in ("analysis", "total") if isinstance(timing.get(key), (int, float))}


def timing_regression(kind: str, ref: Any, tree: Any, scale: float = 1.0, threshold: float = THRESHOLD,
                      min_seconds: float = MIN_SECONDS, status: bool = False) -> Optional[str]:
    """Why the tree's output is a time regression against the reference's, or ``None``: its analysis or total time
    is more than ``threshold`` times the reference's (scaled by ``scale``) and more than ``min_seconds``; with
    ``status`` (the set ``bench``) also an outcome that differs, as ``make bench`` counted it."""
    if status and outcome(kind, ref) != outcome(kind, tree):
        return f"status {outcome(kind, tree)} (reference {outcome(kind, ref)})"
    measured, base = times(kind, tree), times(kind, ref)
    for key in ("analysis", "total"):
        if key in measured and key in base:
            expected = base[key] * scale
            if measured[key] > max(threshold * expected, min_seconds):
                return (f"{key} time {measured[key]:.2f} s, {measured[key] / max(expected, 1e-3):.1f}× the reference "
                        f"({expected:.2f} s scaled)")
    return None


def _scale(run: Path, case: Dict[str, Any], meta: Dict[str, Any]) -> float:
    """The factor for the reference times of ``case``: 1 if the reference ran in this run, else the ratio of this
    run's calibration to the one of the run that measured the cached output."""
    path = calibration_path(output_path(run, case, "ref"))
    try:
        cached = float(path.read_text(encoding="utf-8")) if path.is_file() else None
    except ValueError:
        cached = None
    now = meta.get("calibration")
    return float(now) / cached if cached and isinstance(now, (int, float)) else 1.0


def timing_section(run: Path, cases: List[Dict[str, Any]], meta: Dict[str, Any], threshold: float = THRESHOLD,
                   min_seconds: float = MIN_SECONDS) -> List[str]:
    """The report's time regressions of every analysis, and the table of the set ``bench``."""
    regressions: List[str] = []
    bench: Dict[str, Dict[str, str]] = {}
    for case in cases:
        paths = [output_path(run, case, side) for side in SIDES]
        if not all(p.is_file() for p in paths) or case["kind"] not in ("analyse", "ai"):
            continue
        ref, tree = (load(p) for p in paths)
        scale = _scale(run, case, meta)
        kind = str(case["kind"])
        problem = timing_regression(kind, ref, tree, scale, threshold, min_seconds, status=case["set"] == "bench")
        name = f"{case['set']}/{str(case['engine']).lower()}/{case['name']}"
        if problem:
            regressions.append(f"- `{name}`: {problem}")
        if case["set"] == "bench":
            measured, base = times(kind, tree), times(kind, ref)
            cell = f"{measured['analysis']:.2f}" if "analysis" in measured else outcome(kind, tree)
            if "analysis" in base:
                cell += f" ({base['analysis'] * scale:.2f})"
            bench.setdefault(str(case["name"]), {})[str(case["engine"])] = cell + (" **regression**" if problem else "")
    lines = ["", f"## Time regressions ({len(regressions)})", "",
             f"The analysis and the total time (from the output, without the start of the process) against the "
             f"reference: a regression is more than {threshold:g}× the reference time and more than "
             f"{min_seconds:g} s; reference times from the cache are scaled by the calibration "
             f"(`calibrate`, {meta.get('calibration', '?')} s in this run). In the set `bench` a changed status "
             "counts too. Both sides ran under the same load only where the reference is not from the cache.", ""]
    lines += regressions or ["None."]
    if bench:
        engines = list(dict.fromkeys(str(c["engine"]) for c in cases if c["set"] == "bench"))
        lines += ["", "### The set `bench`", "", "Analysis time in seconds, the reference (scaled) in brackets.", "",
                  "| Program | " + " | ".join(e.lower() for e in engines) + " |", "|---|" + "---|" * len(engines)]
        lines += [f"| `{name}` | " + " | ".join(cells.get(e, "") for e in engines) + " |"
                  for name, cells in bench.items()]
    return lines


def skipped_section(cases: List[Dict[str, Any]], near: Dict[str, Dict[str, Any]], run: Path) -> List[str]:
    """The report's list of the cases skipped near the limit (those still without an output on a side)."""
    rows = []
    for case in cases:
        name = f"{case['set']}/{str(case['engine']).lower()}/{case['name']}"
        if name in near and not all(output_path(run, case, side).is_file() for side in SIDES):
            entry = near[name]
            rows.append(f"- `{name}`: reference {float(entry['seconds']):.0f} s of {float(entry['limit']):.0f} s "
                        f"({entry['source']})")
    if not rows:
        return []
    return ["", f"## Skipped near the limit ({len(rows)})", "",
            f"Their reference took at least {NEAR_LIMIT:g} of the limit or hit it, so neither side ran them; "
            "`make golden FULL=1` runs them (`docs/source/examples.md` says when that is needed).", ""] + rows


def command_report(args: argparse.Namespace) -> int:
    run = _latest(args)
    meta = json.loads((run / "meta.json").read_text(encoding="utf-8"))
    cases = _cases(run)
    rerun = (run / "rerun.json").is_file()
    table: Dict[Tuple[str, str], Counter] = {}
    differences: List[str] = []
    expectations: List[str] = []
    near = {str(e["case"]): e for e in meta.get("skipped_near_limit", [])}
    for case in cases:
        key = (str(case["set"]), str(case["engine"]))
        counts = table.setdefault(key, Counter())
        entry = compare_case(run, case)
        name = f"{case['set']}/{str(case['engine']).lower()}/{case['name']}"
        if entry is None:
            counts["skipped near the limit" if name in near else "pending"] += 1
            continue
        counts["total"] += 1
        if not entry["comparable"]:
            counts["not comparable"] += 1
        elif entry["identical"]:
            counts["identical"] += 1
            counts["reasons differ"] += bool(entry.get("reason_only"))
            counts["lines differ"] += bool(entry.get("lines_only"))
        else:
            details = ", ".join(f"{p} ({entry[p]})" if p in entry else p for p in entry["parts"])
            kind = rerun_kind(run, case) if rerun else None
            differences.append(f"- `{name}`: {details}; outcome {entry['outcomes'][0]} → {entry['outcomes'][1]}"
                               + ("; the reference ran its own text" if "ref_case" in case else "")
                               + (f"; alone: {kind}" if kind else ""))
        note = _expectation(case, load(output_path(run, case, "tree"))) if case.get("expect") else None
        if note:
            expectations.append(f"- `{name}`: {note}")
    engines = list(dict.fromkeys(str(c["engine"]) for c in cases))
    lines = [f"# Golden comparison: {meta['ref']} ({meta['ref_sha']}) vs {meta['tree']}"
             + (f" ({meta['tree_sha']})" if meta.get("tree_sha") else ""), "",
             "Identical outputs after masking the times / cases compared (pending: not finished yet; for `<=` and "
             "`upper_bound_by_superinvariant` the verdict and witness, with the cases whose reason text differs counted apart; with "
             "`--ref-cases`, the cases whose outputs differ only in line numbers are counted apart too).", "",
             "| | " + " | ".join(e.capitalize() if e != "SYMPY" else "SymPy" for e in engines) + " |",
             "|---|" + "---|" * len(engines)]
    for name in dict.fromkeys(str(c["set"]) for c in cases):
        cells = []
        for engine in engines:
            counts = table.get((name, engine), Counter())
            cell = f"{counts['identical']} / {counts['total']}"
            extra = [f"{counts[k]} {k}" for k in ("reasons differ", "lines differ", "not comparable", "pending",
                                                  "skipped near the limit") if counts[k]]
            cells.append(cell + (f" ({', '.join(extra)})" if extra else ""))
        lines.append(f"| `{name}` | " + " | ".join(cells) + " |")
    lines += ["", f"## Differences ({len(differences)})", ""] + (differences or ["None."])
    lines += skipped_section(cases, near, run)
    lines += timing_section(run, cases, meta, getattr(args, "threshold", THRESHOLD),
                            getattr(args, "min_seconds", MIN_SECONDS))
    if meta.get("ref_from_cache"):
        lines += ["", f"{meta['ref_from_cache']} reference outputs came from the cache: they "
                      "were measured under the load of an earlier run; `make golden-rerun` runs both sides again."]
    if meta.get("ref_cases"):
        own = sorted(f"{c['set']}/{str(c['engine']).lower()}/{c['name']}" for c in cases if "ref_case" in c)
        lines += ["", f"## The reference ran its own text ({len(own)})", "",
                  "`--ref-cases`: the input of these cases differs between the two catalogs (the reference's from "
                  "its own catalog, paired by name or `rename.json`).", ""] + [f"- `{n}`" for n in own]
        lines += ["", f"## Only on the reference ({len(meta.get('only_ref', []))})", ""]
        lines += [f"- `{n}`" for n in meta.get("only_ref", [])] or ["None."]
    if expectations:
        lines += ["", f"## Expectation not met ({len(expectations)})", "",
                  "The outcome recorded on main in the sidecar's `expect` (a hint, not a proven target):", ""]
        lines += expectations
    if rerun:
        lines += ["", "Alone: each differing case again, one process at a time, ref then tree, twice "
                      "(`make golden-rerun`): *stable difference*, *load-dependent* (identical alone, both times), "
                      "*nondeterministic* (a side gives different outputs alone) or *unstable*."]
    text = "\n".join(lines) + "\n"
    (run / "report.md").write_text(text, encoding="utf-8")
    (BUILD / "report.md").write_text(text, encoding="utf-8")
    print(text)
    return 0


def command_rerun(args: argparse.Namespace) -> int:
    run = _latest(args)
    meta = json.loads((run / "meta.json").read_text(encoding="utf-8"))
    roots = _roots(meta)
    differing = [c for c in _cases(run) if (e := compare_case(run, c)) is not None and e["comparable"]
                 and not e["identical"]]
    result: Dict[str, Optional[str]] = {}
    started = time.monotonic()
    for number, case in enumerate(differing, 1):
        name = f"{case['set']}/{str(case['engine']).lower()}/{case['name']}"
        if args.budget and time.monotonic() - started > args.budget:
            print(f"budget spent: {len(differing) - number + 1} cases not rerun", file=sys.stderr)
            break
        _progress(f"rerun {number} / {len(differing)}: {name} ({run.name})")
        for attempt in (1, 2):
            run_pair(run, roots, case, folder=f"rerun{attempt}", together=False)
        result[name] = rerun_kind(run, case)
    (run / "rerun.json").write_text(json.dumps(result, indent=1), encoding="utf-8")
    _progress(f"rerun finished: {len(differing)} cases ({run.name}); make golden-report")
    print(json.dumps(result, indent=1))
    return 0


CI_SIZES = {"auto": 6, "rational-function-enumeration": 6, "linear-program-search": 6, "iterate-threshold": 6,
            "explore-occupation-times": 6, "cases": 12, "compare": 6, "leq": 8, "ai": 3}
"""How many cases of each set ``--sets ci`` takes (on both engines; ``select-ci``); the set ``bench`` it takes whole
(:data:`CI_WHOLE`)."""
CI_WHOLE = ("bench",)
"""The sets ``--sets ci`` takes whole: the benchmark set, whose times the CI watches in every pull request."""
CI_FAST = 4.0
"""A case is fast enough for ``--sets ci`` if no run measured more than this many seconds on either engine."""


def select_ci(seconds: Dict[str, float], cases: List[Dict[str, Any]]) -> Dict[str, List[str]]:
    """The sample of ``--sets ci``: per set, :data:`CI_SIZES` names whose cases took at most :data:`CI_FAST` seconds
    on every engine and side in ``seconds`` (``set/ENGINE/name`` -> the most measured), in the order of the hash of
    ``set/name`` (a fixed draw that does not favour the fastest or the first programs)."""
    engines: Dict[Tuple[str, str], List[str]] = {}
    for case in cases:
        engines.setdefault((str(case["set"]), str(case["name"])), []).append(str(case["engine"]))
    chosen: Dict[str, List[str]] = {}
    for name, size in CI_SIZES.items():
        fast = [f"{s}/{n}" for (s, n), found in engines.items() if s == name and
                all(seconds.get(f"{s}/{e}/{n}", CI_FAST + 1) <= CI_FAST for e in golden_cases.ENGINES) and
                len(found) == len(golden_cases.ENGINES)]
        fast.sort(key=lambda key: hashlib.sha256(key.encode("utf-8")).hexdigest())
        chosen[name] = sorted(key.split("/", 1)[1] for key in fast[:size])
    for name in CI_WHOLE:
        chosen[name] = sorted(n for (s, n) in engines if s == name)
    return chosen


def command_select_ci(args: argparse.Namespace) -> int:
    """Prints the sample of ``--sets ci`` from the ``seconds.jsonl`` of full runs (``golden_cases.CI_CASES``)."""
    seconds: Dict[str, float] = {}
    for path in args.seconds:
        for line in Path(path).read_text(encoding="utf-8").splitlines():
            entry = json.loads(line)
            seconds[entry["case"]] = max(seconds.get(entry["case"], 0.0), float(entry["seconds"]))
    sets = list(CI_SIZES) + list(CI_WHOLE)
    print(json.dumps(select_ci(seconds, golden_cases.build(sets, list(golden_cases.ENGINES))), indent=1))
    return 0


def command_status(_args: argparse.Namespace) -> int:
    print(PROGRESS.read_text(encoding="utf-8").strip() if PROGRESS.is_file() else "no golden run yet: make golden")
    return 0


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(prog="benchmarks/golden.py", description=__doc__.split("\n\n", maxsplit=1)[0])
    sub = parser.add_subparsers(dest="command", required=True)
    run = sub.add_parser("run", help="run the cases on both sides")
    run.add_argument("--ref", default="origin/main", help="the reference commit (default origin/main)")
    run.add_argument("--tree", default=None, help="a commit instead of the working tree")
    run.add_argument("--sets", default=",".join(golden_cases.SETS),
                     help=f"comma-separated: {', '.join(golden_cases.SETS)}; or quick, or ci (a sample of all)")
    run.add_argument("--engines", default=None, help="comma-separated: sympy, ginac (default both; quick: sympy)")
    run.add_argument("-j", "--jobs", type=int, default=max(1, (os.cpu_count() or 4) // 2 - 1),
                     help="pairs at once: 2 N processes, a case whose reference is cached takes one (default half "
                          "the cores minus one)")
    run.add_argument("--only", default=None, help="only cases matching SET/ENGINE/NAME (fnmatch)")
    run.add_argument("--full", action="store_true",
                     help=f"also the cases near the limit (reference at least {NEAR_LIMIT} of its limit)")
    run.add_argument("--fresh", action="store_true",
                     help="start over: no finished outputs kept, no cached reference outputs read")
    run.add_argument("--reference-only", action="store_true",
                     help="run only the reference side, to fill the cache (the CI on main)")
    run.add_argument("--no-cache", action="store_true", help="run the reference instead of reading cached outputs")
    run.add_argument("--cache", default=str(CACHE),
                     help="the reference cache (default build/golden/cache of the main checkout, shared by its "
                          "worktrees; or $GOLDEN_CACHE)")
    run.add_argument("--budget", type=float, default=0.0, help="seconds for the whole run (0: no limit)")
    run.add_argument("--allow-lock-difference", action="store_true")
    run.add_argument("--ref-cases", action="store_true",
                     help="the reference runs the cases of its own catalog and texts, paired by name")
    run.add_argument("--rename", default=None,
                     help="with --ref-cases: JSON, old use id or case name -> new one, or {\"sets\": …, \"names\": …}")
    run.add_argument("--output-rename", default=None,
                     help="JSON list of [old, new] strings replaced in order in the masked reference outputs before "
                          "comparing (renames of rule names and messages)")
    sub.add_parser("status", help="progress of the last run")
    sub.add_parser("select-ci", help="the sample of --sets ci from full runs").add_argument(
        "seconds", nargs="+", help="seconds.jsonl of full runs")
    report = sub.add_parser("report", help="compare the finished outputs of the last run")
    report.add_argument("--threshold", type=float, default=THRESHOLD,
                        help=f"a time regression is more than this factor over the scaled reference ({THRESHOLD:g})")
    report.add_argument("--min-seconds", type=float, default=MIN_SECONDS,
                        help=f"times below this are never a regression ({MIN_SECONDS:g})")
    rerun = sub.add_parser("rerun", help="every differing case again, alone, twice")
    rerun.add_argument("--budget", type=float, default=0.0,
                       help="seconds for the reruns (0: no limit); the cases left are not rerun")
    for command in (report, rerun):
        command.add_argument("--run", default=None, help="a run under build/golden/runs (default the last one)")
    args = parser.parse_args(argv)
    commands = {"run": command_run, "status": command_status, "select-ci": command_select_ci,
                "report": command_report, "rerun": command_rerun}
    return commands[args.command](args)


if __name__ == "__main__":
    sys.exit(main())
