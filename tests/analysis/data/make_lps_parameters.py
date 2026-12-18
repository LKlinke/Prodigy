"""
Generates ``lps_parameters.json``, the fixtures of ``tests/analysis/test_lps_parameters.py``, with the command
``linear_program_search`` that v0.7.0 removed. Run it in a checkout of commit 0cd88f4c (the last one with the
command), e.g. a temporary worktree::

    git worktree add --detach /tmp/old 0cd88f4c
    cd /tmp/old && uv sync && uv run python /path/to/make_lps_parameters.py /path/to/lps_parameters.json

Each case runs the command with ``--show-certificates --json FILE`` and its options, and keeps what the strategy
``linear-program-search`` must reproduce with the parameters of the case: the termination probability, the bounds of
the queries and, per certificate, its shape, size, masses and the SHA-256 of its generating function.
"""
import hashlib
import json
import subprocess
import sys
import tempfile
import time
from pathlib import Path

CASES = [
    # (id, program id in the example catalog, queries added to it, old options, new parameters)
    ("walk", "escape_walk", "", [], {}),
    ("walk-shapes", "escape_walk", "", ["--lower", "0;1;30", "--upper", "1;1;4"],
     {"lower": "0;1;30", "upper": "1;1;4"}),
    ("walk-no-upper", "escape_walk", "", ["--no-upper"], {"upper": "none"}),
    ("noisy", "escape_noisy", "", [], {}),
    ("noisy-size", "escape_noisy", "", ["--size", "100"], {"size": "100"}),
    ("noisy-per-query", "escape_noisy", "", ["--per-query"], {"per-query": "always"}),
    ("noisy-expectation", "escape_noisy", "query Ex[y];\n", [], {}),
    ("noisy-expectation-objective", "escape_noisy", "query Ex[y];\n", ["--objective", "mass"], {"objective": "mass"}),
    ("rw-counter-shapes", "rw_counter_23", "", ["--lower", "0,17/20;1,2;16,32", "--upper", "1/2,9/10;2,2;8,16"],
     {"lower": "0,17/20;1,2;16,32", "upper": "1/2,9/10;2,2;8,16"}),
]
SLOW = 5.0
"""Cases whose old run took longer (seconds) are marked slow."""


def _digest(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _certificate(data):
    if data is None:
        return None
    keep = {key: data[key] for key in ("rates", "periods", "tail_start", "template_size", "exit_mass", "total_mass")}
    keep["generating_function_sha256"] = _digest(data["generating_function"])
    return keep


def main(target):
    # the catalog of the checkout the script runs in, so that the programs are those of the old commit
    sys.path.insert(0, str(Path.cwd()))
    from tests.examples.catalog import example_source  # pylint: disable=import-outside-toplevel
    cases = []
    with tempfile.TemporaryDirectory() as tmp:
        for case_id, program, extra, options, params in CASES:
            source = example_source(program) + extra
            program_file = Path(tmp) / f"{case_id}.ppy"
            program_file.write_text(source, encoding="utf-8")
            out = Path(tmp) / f"{case_id}.json"
            start = time.perf_counter()
            subprocess.run(["timeout", "120", "uv", "run", "--no-sync", "prodigy", "--engine", "ginac",
                            "linear_program_search", str(program_file), "--show-certificates", "--json", str(out),
                            *options], check=True, capture_output=True)
            seconds = time.perf_counter() - start
            data = json.loads(out.read_text(encoding="utf-8"))
            entry = {"id": case_id, "program": program, "added": extra, "options": options, "params": params,
                     "slow": seconds > SLOW,
                     "termination": [data["termination_mass"]["lower"], data["termination_mass"]["upper"]],
                     "bounds": {bound["query"]: [bound["lower"], bound["upper"]] for bound in data["bounds"]},
                     "lower": _certificate(data["lower"]), "upper": _certificate(data["upper"])}
            cases.append(entry)
            print(case_id, round(seconds, 1), flush=True)
    commit = subprocess.run(["git", "rev-parse", "HEAD"], check=True, capture_output=True, text=True).stdout.strip()
    Path(target).write_text(json.dumps({"generated_at": commit, "cases": cases}, indent=1) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main(sys.argv[1])
