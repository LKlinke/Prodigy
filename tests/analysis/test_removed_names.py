"""The names renamed in v0.7.0 were removed without aliases or forwarding (#572, decided: no deprecation period): an old
strategy name is an unknown strategy whose error lists the known ones, an old CLI command is unknown, an old Python
name or module path fails to import, and a GUI setup saved with an old name falls back to the default strategy and
says so."""
import importlib
import json
import shutil
import subprocess
from pathlib import Path

import pytest
from click.testing import CliRunner

from prodigy.analysis import tools
from prodigy.analysis.decisions import parse_decisions, validate_decisions
from prodigy.analysis.loops.registry import get_loop_strategy, loop_strategies, menu_entries
from prodigy.cli import cli
from tests.programs import GEOMETRIC_LOOP, with_queries

GEOMETRIC = with_queries(GEOMETRIC_LOOP, "Pr[c == 0]", "Ex[c]")

# the strategy names of v0.6
OLD_STRATEGIES = ["invariant", "evt_invariant", "evt_synthesis", "ai_invariant", "unroll", "mass_threshold",
                  "evt_subinvariant", "evt_sandwich", "evt_iterate"]


# the strategy names of v0.7.0 development with underscores, before decision 34 hyphenated them
UNDERSCORED = ["check_program_equivalence", "check_occupation_invariant", "rational_function_enumeration",
               "ask_language_model_for_superinvariant", "ask_language_model_for_subinvariant",
               "check_finite_occupation_subinvariant", "linear_program_search", "explore_occupation_times"]


def _known():
    return [strategy.name for strategy in loop_strategies()]


@pytest.mark.parametrize("old", OLD_STRATEGIES + UNDERSCORED)
def test_an_old_strategy_name_is_unknown(old):
    with pytest.raises(KeyError, match=f"Unknown loop strategy '{old}'. Known strategies: auto, "):
        get_loop_strategy(old)
    problems = validate_decisions(parse_decisions({"*": {"strategy": old, "params": {}}}))
    assert len(problems) == 1 and f"Unknown loop strategy '{old}'" in problems[0]
    assert all(name in problems[0] for name in _known())


@pytest.mark.parametrize("option", ["--loop", "--decisions"])
def test_the_cli_refuses_an_old_name_and_lists_the_known_ones(tmp_path, option):
    program = tmp_path / "geometric.ppy"
    program.write_text(GEOMETRIC)
    if option == "--loop":
        value = "0=unroll:iterations=5"
    else:
        decisions = tmp_path / "decisions.json"
        decisions.write_text(json.dumps({"0": {"strategy": "unroll", "params": {"iterations": 5}}}))
        value = str(decisions)
    result = CliRunner().invoke(cli, ["analyze", str(program), "--json", option, value])
    assert result.exit_code == 2
    assert "Unknown loop strategy 'unroll'. Known strategies: " in result.output
    assert all(name in result.output for name in _known())


@pytest.mark.parametrize("old", ["evt_lower_bound", "evt_sandwich", "check_equality", "independent_vars",
                                 "invariant_synthesis", "loop_strategies", "print-strategies", "print-pos-heuristics",
                                 "print-template-heuristics", "check-finite-occupation-subinvariant",
                                 "linear-program-search"])
def test_an_old_cli_command_is_unknown(old):
    result = CliRunner().invoke(cli, [old, "program.ppy"])
    assert result.exit_code == 2 and f"No such command '{old}'" in result.output


def test_the_menu_numbers_its_entries_by_group():
    keys = {key: (decision.strategy, decision.params) for key, _, decision, _ in menu_entries()}
    assert keys == {
        "1": ("auto", {}),
        "2": ("check-program-equivalence", {}),
        "3": ("check-occupation-invariant", {}),
        "4": ("rational-function-enumeration", {}),
        "5": ("ask-language-model-for-superinvariant", {}),
        "6": ("iterate", {}),
        "7": ("iterate", {"iterations": "unlimited"}),
        "8": ("check-finite-occupation-subinvariant", {}),
        "9": ("ask-language-model-for-subinvariant", {}),
        "10": ("linear-program-search", {}),
        "11": ("explore-occupation-times", {}),
    }


def test_the_gui_gets_no_alias_table():
    from prodigy.web.app import create_app  # pylint: disable=import-outside-toplevel
    meta = create_app().test_client().get("/api/meta", headers={"Host": "localhost:8080"}).get_json()
    assert "strategy_aliases" not in meta


SETUP_CHECK = """
const m = await import(%(module)r);
const strategies = %(strategies)s;
const saved = {
  decisions: {
    "0": { strategy: "mass_threshold", params: { threshold: "0.99", max_iterations: 30 } },
    "1": { strategy: "iterate", params: { iterations: 5 } },
    "2": { strategy: 7 },
  },
};
const setup = m.restoreSetup(saved, { strategies, engines: [] });
console.log(JSON.stringify({
  unknown: Object.fromEntries(Object.entries(setup.decisions).map(([k, d]) => [k, m.unknownStrategy(d, strategies)])),
  missing: m.unknownStrategy(undefined, strategies),
}));
"""


@pytest.mark.skipif(shutil.which("node") is None, reason="needs Node.js")
def test_the_gui_finds_a_saved_strategy_that_no_longer_exists(tmp_path):
    """A setup saved before v0.7.0 restores without an error; its decision with an old name is reported as unknown,
    so that the loop's card uses the default strategy and says so (setup.js)."""
    module = Path(__file__).parents[2] / "prodigy" / "web" / "static" / "app" / "mode-setup.js"
    script = tmp_path / "check.mjs"
    strategies = [{"name": name} for name in _known()]
    script.write_text(SETUP_CHECK % {"module": module.as_uri(), "strategies": json.dumps(strategies)},
                      encoding="utf-8")
    output = json.loads(subprocess.run(["node", str(script)], capture_output=True, text=True, timeout=60,
                                       check=True).stdout)
    assert output == {"unknown": {"0": "mass_threshold", "1": None, "2": None}, "missing": None}


# ---- the old Python names ------------------------------------------------------------------------------------

@pytest.mark.parametrize("name", ["evt_invariant_check", "synthesize_evt_invariants", "evt_subinvariant_verification",
                                  "evt_sandwich", "STRATEGY_ALIASES", "resolve_decision"])
def test_an_old_tool_name_is_gone(name):
    from prodigy.analysis import loop_strategies as front_end  # pylint: disable=import-outside-toplevel
    assert not hasattr(tools, name) and not hasattr(front_end, name)


@pytest.mark.parametrize("module", ["prodigy.analysis.loops.presets", "prodigy.analysis.loops.unrolling",
                                    "prodigy.analysis.loops.invariants.park"])
def test_an_old_module_is_gone(module):
    with pytest.raises(ModuleNotFoundError):
        importlib.import_module(module)


# the names of the rules and operators of v0.6 (#572 PR 4) and the helpers the outcome type replaced
OLD_NAMES = [
    ("prodigy.analysis.loops.rules.lower_bound_by_iteration", "VisitingTimes"),
    ("prodigy.analysis.loops.rules.lower_bound_by_iteration", "KleeneState"),
    ("prodigy.analysis.loops.rules.lower_bound_by_iteration", "kleene"),
    ("prodigy.analysis.loops.rules.lower_bound_by_iteration", "kleene_guarantee"),
    ("prodigy.analysis.loops.rules.upper_bound_by_superinvariant", "park"),
    ("prodigy.analysis.loops.rules.upper_bound_by_superinvariant", "park_program"),
    ("prodigy.analysis.loops.rules.upper_bound_by_superinvariant", "upper_bound"),
    ("prodigy.analysis.loops.rules.lower_bound_by_finite_subinvariant", "lower_induction"),
    ("prodigy.analysis.loops.rules.lower_bound_by_finite_subinvariant", "NONNEG"),
    ("prodigy.analysis.loops.rules.common", "KLEENE"),
    ("prodigy.analysis.loops.rules.common", "LOWER_INDUCTION"),
    ("prodigy.analysis.loops.rules.common", "PARK"),
    ("prodigy.analysis.loops.rules.common", "EXACT_FIXED_POINT"),
    ("prodigy.analysis.loops.rules.common", "RuleResult"),
    ("prodigy.analysis.loops.rules.common", "body_allows"),
    ("prodigy.analysis.loops.rules.operators", "evt_operator"),
    ("prodigy.analysis.loops.rules.operators", "loop_step"),
    ("prodigy.analysis.loops.rules.operators", "transformer"),
    ("prodigy.analysis.loops.invariants.exact.invariant_verification", "is_evt_fixed_point"),
    ("prodigy.language.operations", "cav_phi"),
]


@pytest.mark.parametrize("module, old", OLD_NAMES)
def test_an_old_rule_name_is_gone(module, old):
    with pytest.raises(AttributeError, match=f"has no attribute '{old}'"):
        getattr(importlib.import_module(module), old)


@pytest.mark.parametrize("module", ["prodigy.analysis.loops.rules.kleene", "prodigy.analysis.loops.rules.park",
                                    "prodigy.analysis.loops.rules.lower_induction",
                                    "prodigy.analysis.loops.rules.exact_fixed_point", "prodigy.util.deprecation"])
def test_an_old_rule_module_is_gone(module):
    with pytest.raises(ModuleNotFoundError):
        importlib.import_module(module)

