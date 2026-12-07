"""The old strategy names of v0.6 are deprecated aliases until v0.8.0 (#572 PR 5): one test per row of
:data:`~prodigy.analysis.loops.registry.STRATEGY_ALIASES` runs the old and the new decision and compares the
results, and the old name warns. The old CLI commands warn and print what the new ones print."""
import json
import re
import shutil
import subprocess
import sys
import warnings
from pathlib import Path

import pytest
from click.testing import CliRunner

from prodigy.analysis import ai_candidates, tools
from prodigy.analysis.ai_candidates import Provider
from prodigy.analysis.analyzer import frame_in
from prodigy.analysis.config import ForwardAnalysisConfig
from prodigy.analysis.context import ProgramState
from prodigy.analysis.instructionhandler.program_info import ProgramInfo
from prodigy.analysis.loops.api import CandidateGenerator, CandidateKind
from prodigy.analysis.loops.invariants.bounds.subinvariant import check_finite_occupation_subinvariant
from prodigy.analysis.loops.invariants.exact.heuristics.strategies import SynthesisStrategies
from prodigy.analysis.loops.invariants.exact.invariant_synthesis import SynthesisRun
from prodigy.analysis.loops.registry import STRATEGY_ALIASES, get_loop_strategy, menu_entries, resolve_decision
from prodigy.analysis.loop_strategies import LoopDecision
from prodigy.analysis.session import AnalysisSession
from prodigy.cli import cli
from prodigy.language import parse_program
from tests.programs import GEOMETRIC_LOOP, with_queries

GEOMETRIC = with_queries(GEOMETRIC_LOOP, "Pr[c == 0]", "Ex[c]")
WITH_TEMP = """x: nat;
c: nat;
temp: nat;
x = 1;
while (x == 1) {
    {
        x = 0;
    } [1/2] {
        c = c + 1;
    }
    temp = 0;
}
query Pr[c == 0];
query Ex[c];
"""
EQUIVALENT = """x: nat;
c: nat;
temp: nat;
if (x == 1) {
    temp = geometric(1/2);
    c = c + temp;
    x = 0;
    temp = 0;
} else {
    skip;
}
"""
INVARIANT = "(x + 1/2)/(1 - c/2)"
SUBINVARIANT = "(x + 1/2)/(1 - c/2)/2"

# (old decision, the new decision it means, the answers of a fake language model or None); one per alias row
CASES = [
    ({"strategy": "invariant", "params": {"invariant": EQUIVALENT}},
     {"strategy": "check_program_equivalence", "params": {"invariant": EQUIVALENT}}, None),
    ({"strategy": "evt_invariant", "params": {"invariant": INVARIANT}},
     {"strategy": "check_occupation_invariant", "params": {"invariant": INVARIANT}}, None),
    ({"strategy": "evt_synthesis", "params": {"max_degree": 1, "time_limit": 30}},
     {"strategy": "rational_function_enumeration", "params": {"max_degree": 1, "time_limit": 30}}, None),
    ({"strategy": "ai_invariant", "params": {"form": "evt_subinvariant", "attempts": 1}},
     {"strategy": "ask_language_model_for_subinvariant", "params": {"attempts": 1}}, [SUBINVARIANT]),
    ({"strategy": "ai_invariant", "params": {"form": "evt_invariant", "attempts": 1}},
     {"strategy": "ask_language_model_for_superinvariant", "params": {"attempts": 1}}, [INVARIANT]),
    ({"strategy": "unroll", "params": {"iterations": 7}},
     {"strategy": "iterate", "params": {"iterations": 7}}, None),
    ({"strategy": "mass_threshold", "params": {"threshold": "0.9", "max_iterations": 40}},
     {"strategy": "iterate", "params": {"threshold": "0.9", "iterations": 40}}, None),
    ({"strategy": "evt_subinvariant", "params": {"subinvariant": SUBINVARIANT}},
     {"strategy": "check_finite_occupation_subinvariant", "params": {"subinvariant": SUBINVARIANT}}, None),
    ({"strategy": "evt_sandwich", "params": {}}, {"strategy": "linear_program_search", "params": {}}, None),
    ({"strategy": "evt_iterate", "params": {"iterations": 4}},
     {"strategy": "explore_occupation_times", "params": {"iterations": 4}}, None),
]


def test_every_alias_row_has_a_case():
    rows = [(row["old"], row["new"]) for row in STRATEGY_ALIASES]
    assert rows == [(old["strategy"], new["strategy"]) for old, new, _ in CASES]


def _masked(value):
    """The result without its timings and the decision as it was written (the only parts that may differ)."""
    if isinstance(value, dict):
        return {key: _masked(item) for key, item in value.items()
                if not re.search(r"tim(e|ing)|seconds|elapsed|duration", key) and key not in ("decision", "decisions")}
    if isinstance(value, list):
        return [_masked(item) for item in value]
    return value


def _analyse(decision, monkeypatch, answers):
    source = WITH_TEMP if decision["params"].get("invariant") == EQUIVALENT else GEOMETRIC
    if answers is not None:
        monkeypatch.setattr(ai_candidates, "get_provider",
                            lambda env=None: Provider("fake", "fake-model", lambda _system, _user: answers[0]))
    session = AnalysisSession(parse_program(source), source=source, config=ForwardAnalysisConfig(),
                              decisions={"0": decision}, capture_output=True)
    return session.run().to_json()


@pytest.mark.parametrize("old, new, answers", CASES, ids=[f"{old['strategy']}->{new['strategy']}"
                                                          for old, new, _ in CASES])
def test_an_old_decision_warns_and_gives_the_result_of_the_new_one(old, new, answers, monkeypatch):
    with warnings.catch_warnings():
        warnings.simplefilter("error", DeprecationWarning)  # the new name does not warn
        expected = _analyse(new, monkeypatch, answers)
    assert expected["status"] == "ok", expected.get("error")
    with pytest.warns(DeprecationWarning, match=f"The loop strategy '{old['strategy']}' was renamed in v0.7.0; "
                                                f"the old name is removed in v0.8.0. Use {new['strategy']}"):
        result = _analyse(old, monkeypatch, answers)
    assert _masked(result) == _masked(expected)


def test_resolution_renames_drops_and_completes_parameters():
    with pytest.warns(DeprecationWarning, match="Use iterate:threshold=0.99,iterations=unlimited"):
        assert resolve_decision(LoopDecision("mass_threshold", {"threshold": "0.99"})) == \
               LoopDecision("iterate", {"threshold": "0.99", "iterations": "unlimited"})
    with pytest.warns(DeprecationWarning):
        assert resolve_decision(LoopDecision("ai_invariant", {"form": " evt_subinvariant ", "attempts": 2})) == \
               LoopDecision("ask_language_model_for_subinvariant", {"attempts": 2})
    with warnings.catch_warnings():
        warnings.simplefilter("error", DeprecationWarning)
        current = LoopDecision("iterate", {"iterations": 3})
        assert resolve_decision(current) is current


def test_an_old_name_alone_gives_the_strategy_it_means():
    with pytest.warns(DeprecationWarning, match="'unroll' was renamed"):
        assert get_loop_strategy("unroll") is get_loop_strategy("iterate")
    with pytest.raises(KeyError, match="iterate"):
        get_loop_strategy("no_such_strategy")


def test_the_cli_loop_option_takes_old_names(tmp_path):
    program = tmp_path / "geometric.ppy"
    program.write_text(GEOMETRIC)
    runner = CliRunner()
    old = runner.invoke(cli, ["analyze", str(program), "--json", "--loop", "0=unroll:iterations=5"])
    new = runner.invoke(cli, ["analyze", str(program), "--json", "--loop", "0=iterate:iterations=5"])
    assert old.exit_code == 0 and new.exit_code == 0, old.output
    assert "'unroll' was renamed" in old.stderr and "renamed" not in new.stderr
    assert _masked(json.loads(old.stdout)) == _masked(json.loads(new.stdout))


def test_the_menu_keeps_its_historic_keys():
    keys = {key: (decision.strategy, decision.params) for key, _, decision, _ in menu_entries()}
    assert keys == {
        "1": ("check_program_equivalence", {}),
        "2": ("iterate", {}),
        "3": ("iterate", {"iterations": "unlimited"}),
        "4": ("explore_occupation_times", {}),
        "5": ("check_occupation_invariant", {}),
        "6": ("rational_function_enumeration", {}),
        "7": ("check_finite_occupation_subinvariant", {}),
        "8": ("linear_program_search", {}),
        "9": ("ask_language_model_for_superinvariant", {}),
        "10": ("auto", {}),
        "11": ("ask_language_model_for_subinvariant", {}),
    }


def _cpu_free(output: str) -> str:
    return re.sub(r"CPU-time elapsed: [0-9.]+ seconds", "", output)


@pytest.mark.parametrize("old, new, args", [
    ("evt_lower_bound", "check_finite_occupation_subinvariant", ["--invariant", SUBINVARIANT]),
    ("evt_sandwich", "linear_program_search", []),
])
def test_old_cli_commands_warn_and_print_the_same(tmp_path, old, new, args):
    program = tmp_path / "geometric.ppy"
    program.write_text(GEOMETRIC)
    runner = CliRunner()
    with pytest.warns(DeprecationWarning, match=f"`prodigy {old}` was renamed to `prodigy {new}`"):
        before = runner.invoke(cli, [old, str(program), *args])
    after = runner.invoke(cli, [new, str(program), *args])
    assert before.exit_code == 0 and after.exit_code == 0, before.output
    assert f"`prodigy {old}` was renamed to `prodigy {new}` in v0.7.0" in before.stderr
    assert _cpu_free(before.stdout) == _cpu_free(after.stdout)
    assert old not in runner.invoke(cli, ["--help"]).output  # hidden


SETUP_CHECK = """
const m = await import(%(module)r);
const aliases = %(aliases)s;
const saved = {
  "0": { strategy: "mass_threshold", params: { threshold: "0.99", max_iterations: 30 } },
  "1": { strategy: "ai_invariant", params: { form: "evt_subinvariant", attempts: 2 } },
  "2": { strategy: "ai_invariant", params: { form: "evt_invariant" } },
  "3": { strategy: "unroll", params: { iterations: 5 } },
  "4": { strategy: "iterate", params: { iterations: 5 } },
};
const current = saved["4"];
const changed = m.resolveDecisions(saved, aliases);
const graveyard = { "0": [{ strategy: "evt_iterate", params: {} }] };
m.resolveGraveyard(graveyard, aliases);
console.log(JSON.stringify({ resolved: saved, changed, same: m.resolveDecision(current, aliases) === current,
  graveyard }));
"""


@pytest.mark.skipif(shutil.which("node") is None, reason="needs Node.js")
def test_the_gui_restores_a_saved_setup_with_old_names(tmp_path):
    """A setup saved before v0.7.0 is mapped through the alias table that /api/meta sends, like the server does."""
    module = Path(__file__).parents[2] / "prodigy" / "web" / "static" / "app" / "mode-setup.js"
    script = tmp_path / "check.mjs"
    script.write_text(SETUP_CHECK % {"module": module.as_uri(), "aliases": json.dumps(list(STRATEGY_ALIASES))},
                      encoding="utf-8")
    output = json.loads(subprocess.run(["node", str(script)], capture_output=True, text=True, timeout=60,
                                       check=True).stdout)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)
        server = {key: resolve_decision(LoopDecision(d["strategy"], d["params"])) for key, d in
                  {"0": {"strategy": "mass_threshold", "params": {"threshold": "0.99", "max_iterations": 30}},
                   "1": {"strategy": "ai_invariant", "params": {"form": "evt_subinvariant", "attempts": 2}},
                   "2": {"strategy": "ai_invariant", "params": {"form": "evt_invariant"}},
                   "3": {"strategy": "unroll", "params": {"iterations": 5}}}.items()}
    for key, decision in server.items():
        assert output["resolved"][key] == {"strategy": decision.strategy, "params": decision.params}, key
    assert output["resolved"]["0"] == {"strategy": "iterate", "params": {"threshold": "0.99", "iterations": 30}}
    assert output["resolved"]["4"] == {"strategy": "iterate", "params": {"iterations": 5}}
    assert output["changed"] and output["same"]
    assert output["graveyard"] == {"0": [{"strategy": "explore_occupation_times", "params": {}}]}


# ---- the old Python names of v0.6 ------------------------------------------------------------------------------

def _geometric_loop():
    config = ForwardAnalysisConfig()
    program = parse_program(GEOMETRIC)
    session = AnalysisSession.detached(config)
    frame = frame_in(session, ProgramInfo(program))
    start = config.factory.from_expr("x", "x", "c")  # after x = 1
    return config, frame, program.instructions[1], start


def test_the_old_tool_functions_warn_and_forward():
    config, frame, loop, start = _geometric_loop()
    invariant = config.factory.from_expr(INVARIANT, "x", "c")
    with pytest.warns(DeprecationWarning, match="evt_invariant_check is deprecated.*UserInput"):
        terminating = tools.evt_invariant_check(frame, loop, start, invariant)[0]
    assert terminating.is_equal(config.factory.from_expr("1/(2 - c)", "x", "c")).proven
    strategy = SynthesisStrategies.from_config(config, ["x", "c"], 1)
    with pytest.warns(DeprecationWarning, match="synthesize_evt_invariants is deprecated.*RationalFunctionEnumeration"):
        found = tools.synthesize_evt_invariants(frame, loop, start, strategy, SynthesisRun(time_limit=30))
    assert any(positive is True and candidate.is_equal(invariant).proven for candidate, positive in found)
    subinvariant = config.factory.from_expr(SUBINVARIANT, "x", "c")
    zero = config.factory.from_expr("0", "x", "c")
    with pytest.warns(DeprecationWarning, match="evt_subinvariant_verification was renamed to "
                                                "check_finite_occupation_subinvariant"):
        old = tools.evt_subinvariant_verification(frame, loop, ProgramState(start, zero), subinvariant)
    new = check_finite_occupation_subinvariant(frame, loop, ProgramState(start, zero), subinvariant)
    assert old.values["exit_part"].is_equal(new.values["exit_part"]).proven


def test_the_old_preset_names_forward_or_name_their_replacement():
    from prodigy.analysis.loops import presets  # pylint: disable=import-outside-toplevel
    with pytest.warns(DeprecationWarning, match="presets.INVARIANT was renamed to .*CandidateKind.SUPERINVARIANT"):
        assert presets.INVARIANT is CandidateKind.SUPERINVARIANT
    with pytest.warns(DeprecationWarning, match="presets.Source was renamed"):
        assert presets.Source is CandidateGenerator
    for name, replacement in (("Preset", "LoopStrategy"), ("Presentation", "outcome="), ("user", "UserInput"),
                              ("TEMPLATES", "Candidate.generator")):
        with pytest.raises(ImportError, match=replacement):
            getattr(presets, name)


@pytest.mark.parametrize("old, new", [
    ("prodigy.analysis.loops.unrolling", "prodigy.analysis.loops.iteration"),
    ("prodigy.analysis.loops.invariants.park", "prodigy.analysis.loops.invariants.program_equivalence"),
])
def test_the_old_modules_are_the_new_ones(old, new):
    """A module warning is given once per process, so this runs in a fresh interpreter."""
    code = ("import warnings, importlib\n"
            "with warnings.catch_warnings(record=True) as caught:\n"
            "    warnings.simplefilter('always', DeprecationWarning)\n"
            f"    old = importlib.import_module('{old}')\n"
            f"assert old is importlib.import_module('{new}')\n"
            f"assert any('{old} was renamed to {new}' in str(w.message) for w in caught), caught\n")
    result = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=60, check=False)
    assert result.returncode == 0, result.stderr


def test_the_gui_gets_the_alias_table():
    from prodigy.web.app import create_app  # pylint: disable=import-outside-toplevel
    meta = create_app().test_client().get("/api/meta", headers={"Host": "localhost:8080"}).get_json()
    assert meta["strategy_aliases"] == json.loads(json.dumps(list(STRATEGY_ALIASES)))


def test_the_old_name_of_the_linear_program_search_forwards():
    from prodigy.analysis.loops.invariants.bounds import sandwich  # pylint: disable=import-outside-toplevel
    for module in (sandwich, tools):
        with pytest.warns(DeprecationWarning, match="evt_sandwich was renamed to linear_program_search"):
            assert module.evt_sandwich is sandwich.linear_program_search
