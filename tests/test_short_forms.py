"""Short forms of the loop strategies, the exploration mode and the CLI commands (decisions 31 and 32 of
``docs/source/design-measure.md``) and the shell completion: names and short forms are disjoint, every short form
follows the rule or is a listed exception, a short form runs like its long name, clashes are refused at
registration, and the completion offers the long names."""
import json
import os
import re

import click
import pytest
from click.shell_completion import ShellComplete, get_completion_class
from click.testing import CliRunner

from prodigy.analysis import ai_candidates
from prodigy.analysis.ai_candidates import Provider
from prodigy.analysis.config import ForwardAnalysisConfig
from prodigy.analysis.decisions import parse_decisions, read_decision, validate_decisions
from prodigy.analysis.loop_strategies import (LoopStrategy, StrategyTexts, get_loop_strategy, loop_strategies,
                                              register_loop_strategy, short_form)
from prodigy.analysis.loops import registry
from prodigy.analysis.session import AnalysisSession
from prodigy.cli import cli
from prodigy.cli.group import COMMAND_SHORT_FORM_EXCEPTIONS
from prodigy.language import parse_program
from prodigy.util.short_forms import ShortForms, short_form_by_rule
from tests.programs import GEOMETRIC_LOOP, with_queries

GEOMETRIC = with_queries(GEOMETRIC_LOOP, "Pr[c == 0]", "Ex[c]")
INVARIANT = "(x + 1/2)/(1 - c/2)"
"""The exact occupation invariant of the geometric loop, also a finite subinvariant."""

# The table of decision 32: long name -> short form.
STRATEGY_TABLE = {
    "auto": "auto",
    "check_program_equivalence": "cpe",
    "check_occupation_invariant": "coi",
    "rational_function_enumeration": "rfe",
    "ask_language_model_for_superinvariant": "ai-sup",
    "ask_language_model_for_subinvariant": "ai-sub",
    "iterate": "iter",
    "check_finite_occupation_subinvariant": "cfos",
    "linear_program_search": "lps",
    "explore_occupation_times": "eot",
}
COMMAND_TABLE = {
    "analyze": "analyze",
    "check_equality": "ce",
    "check_finite_occupation_subinvariant": "cfos",
    "independent_vars": "iv",
    "invariant_synthesis": "synth",
    "linear_program_search": "lps",
    "loop_strategies": "strategies",
    "main": "main",
    "outline": "outline",
    "print-pos-heuristics": "pph",
    "print-strategies": "ps",
    "print-template-heuristics": "pth",
    "web": "web",
}
OLD_NAMES = ["invariant", "evt_invariant", "evt_synthesis", "ai_invariant", "unroll", "mass_threshold",
             "evt_subinvariant", "evt_sandwich", "evt_iterate", "evt_lower_bound"]


def _strategy_forms():
    return {strategy.name: short_form(strategy.name) for strategy in loop_strategies()}


def _command_forms():
    return cli.short_forms.items()


# --- the rule and the table ---------------------------------------------------------------------------------------

@pytest.mark.parametrize("name, expected", [
    ("linear_program_search", "lps"), ("print-pos-heuristics", "pph"), ("iterate", "iterate"), ("web", "web"),
    ("mixed_separators-here_too", "msht"),
])
def test_the_rule_takes_the_first_letters(name, expected):
    assert short_form_by_rule(name) == expected


def test_the_rule_tells_names_with_the_same_first_letters_apart():
    names = ["ask_language_model_for_superinvariant", "ask_language_model_for_subinvariant"]
    assert [short_form_by_rule(name, names) for name in names] == ["almfsup", "almfsub"]
    # the shortest prefix that tells the words apart, at least three letters
    for pair, expected in [(["make_apple_tart", "make_apricot_tart"], ["mappt", "maprt"]),
                           (["fast_pear", "fast_plum"], ["fpea", "fplu"]),
                           (["take_some", "take_somewhat"], ["tsome", "tsomew"])]:
        assert [short_form_by_rule(name, pair) for name in pair] == expected


def test_the_strategies_and_commands_have_the_forms_of_the_table():
    assert _strategy_forms() == STRATEGY_TABLE
    assert _command_forms() == COMMAND_TABLE


@pytest.mark.parametrize("forms, exceptions", [
    (_strategy_forms, registry.SHORT_FORM_EXCEPTIONS), (_command_forms, COMMAND_SHORT_FORM_EXCEPTIONS)])
def test_every_short_form_follows_the_rule_or_is_a_listed_exception(forms, exceptions):
    names = list(forms())
    for name, short in forms().items():
        by_rule = short_form_by_rule(name, names)
        if name in exceptions:
            assert short == exceptions[name] != by_rule, name
        else:
            assert short == by_rule, name


@pytest.mark.parametrize("forms", [_strategy_forms, _command_forms])
def test_names_and_short_forms_are_disjoint(forms):
    names = set(forms())
    shorts = [short for name, short in forms().items() if short != name]
    assert len(set(forms().values())) == len(forms())  # one short form per name
    assert not names & set(shorts)
    assert not set(forms().values()) & set(OLD_NAMES)


def test_a_command_and_the_strategy_it_runs_share_one_short_form():
    strategies, commands = _strategy_forms(), _command_forms()
    for name, short in commands.items():
        clash = [other for other, other_short in strategies.items() if short in (other, other_short)]
        assert clash in ([], [name]), name


@pytest.mark.parametrize("rule_form", ["almfsup", "almfsub", "almfs"])
def test_the_rule_forms_that_an_exception_replaces_are_not_accepted(rule_form):
    problems = validate_decisions(parse_decisions({"0": rule_form}))
    assert len(problems) == 1 and f"Unknown loop strategy '{rule_form}'" in problems[0]


@pytest.mark.parametrize("rule_form", ["is", "ls"])
def test_the_command_rule_forms_that_an_exception_replaces_are_unknown(rule_form):
    result = CliRunner().invoke(cli, [rule_form, "--help"])
    assert result.exit_code == 2 and f"No such command '{rule_form}'" in result.output


def test_short_forms_are_matched_exactly():
    for text in ["ai_sup", "AI-SUP", "lp", "lpss", "Lps", " lps"]:
        with pytest.raises(KeyError, match="Unknown loop strategy"):
            get_loop_strategy(text)


# --- a short form runs like its long name -------------------------------------------------------------------------

def _without_times(value):
    if isinstance(value, dict):
        return {key: _without_times(item) for key, item in value.items() if key not in ("time", "timing", "seconds", "prodigy_version")}
    if isinstance(value, list):
        return [_without_times(item) for item in value]
    return value


def _analyse(decision):
    session = AnalysisSession(parse_program(GEOMETRIC), source=GEOMETRIC, config=ForwardAnalysisConfig(),
                              decisions={"0": decision}, capture_output=True)
    return _without_times(session.run().to_json())


PARAMS = {
    "auto": {"time_limit": 2},
    "check_program_equivalence": {"invariant": "x: nat;\nc: nat;\nx = 0;\n"},
    "check_occupation_invariant": {"invariant": INVARIANT},
    "rational_function_enumeration": {"max_degree": 1, "time_limit": 20},
    "iterate": {"iterations": 3},
    "check_finite_occupation_subinvariant": {"subinvariant": INVARIANT},
    "explore_occupation_times": {"iterations": 3},
}


@pytest.mark.parametrize("name", list(STRATEGY_TABLE))
def test_a_short_form_runs_like_its_long_name(name, monkeypatch):
    # the exact invariant, which is a superinvariant and ends the search for subinvariants (no network)
    monkeypatch.setattr(ai_candidates, "get_provider",
                        lambda env=None: Provider("fake", "fake-model", lambda system, user: INVARIANT))
    params = PARAMS.get(name, {})
    short = _analyse({"strategy": STRATEGY_TABLE[name], "params": params})
    assert short == _analyse({"strategy": name, "params": params})
    assert short["input"]["decisions"]["0"]["strategy"] == name  # the records keep the long name


def test_a_short_form_in_a_text_decision_is_resolved_to_the_long_name():
    assert read_decision("iter:iterations=10").to_json() == {"strategy": "iterate", "params": {"iterations": "10"}}
    assert read_decision({"strategy": "ai-sub", "params": {}}).strategy == "ask_language_model_for_subinvariant"


@pytest.mark.parametrize("option", ["--loop", "--decisions"])
def test_the_cli_accepts_a_short_form(tmp_path, option):
    program = tmp_path / "geometric.ppy"
    program.write_text(GEOMETRIC)
    outputs = []
    for name in ["iter", "iterate"]:
        if option == "--loop":
            value = f"0={name}:iterations=4"
        else:
            decisions = tmp_path / f"{name}.json"
            decisions.write_text(json.dumps({"0": {"strategy": name, "params": {"iterations": 4}}}))
            value = str(decisions)
        result = CliRunner().invoke(cli, ["analyze", str(program), "--json", option, value])
        assert result.exit_code == 0, result.output
        outputs.append(_without_times(json.loads(result.output)))
    assert outputs[0] == outputs[1]
    assert outputs[0]["loops"][0]["strategy"] == "iterate"


@pytest.mark.parametrize("name", list(COMMAND_TABLE))
def test_a_command_short_form_runs_the_command(name):
    long_help = CliRunner().invoke(cli, [name, "--help"])
    short_help = CliRunner().invoke(cli, [COMMAND_TABLE[name], "--help"])
    assert long_help.exit_code == short_help.exit_code == 0
    assert short_help.output == long_help.output  # the usage line names the long command


TIMES = r"[0-9.]+ seconds"


def test_a_command_short_form_runs_like_the_long_name(tmp_path):
    program = tmp_path / "geometric.ppy"
    program.write_text(GEOMETRIC)
    for long, short, args in [("loop_strategies", "strategies", ["--json"]), ("outline", "outline", [str(program)]),
                              ("check_equality", "ce", [str(program), str(program)])]:
        results = [CliRunner().invoke(cli, [command, *args]) for command in (long, short)]
        assert results[0].exit_code == results[1].exit_code
        assert re.sub(TIMES, "", results[0].output) == re.sub(TIMES, "", results[1].output), long


def test_the_listings_show_the_short_forms():
    listing = CliRunner().invoke(cli, ["loop_strategies"]).output
    assert "linear_program_search (lps)" in listing and "ask_language_model_for_subinvariant (ai-sub)" in listing
    assert "auto (auto)" not in listing
    as_json = json.loads(CliRunner().invoke(cli, ["loop_strategies", "--json"]).output)
    assert {entry["name"]: entry["short_form"] for entry in as_json} == STRATEGY_TABLE
    help_text = CliRunner().invoke(cli, ["--help"]).output
    assert "loop_strategies (strategies)" in help_text and "print-strategies (ps)" in help_text


# --- clashes are refused at registration --------------------------------------------------------------------------

def _strategy(name):
    return LoopStrategy(name=name, texts=StrategyTexts(title=name, description=name), soundness="lower bound",
                        rule=lambda task, candidates, stop, shown: None)


@pytest.fixture
def clean_registry():
    before = dict(registry._REGISTRY)  # pylint: disable=protected-access
    forms = registry._SHORT_FORMS.items()  # pylint: disable=protected-access
    yield
    registry._REGISTRY.clear()  # pylint: disable=protected-access
    registry._REGISTRY.update(before)  # pylint: disable=protected-access
    registry._SHORT_FORMS._short = forms  # pylint: disable=protected-access


@pytest.mark.usefixtures("clean_registry")
@pytest.mark.parametrize("name, clash", [
    ("lps", "short form 'lps'"),  # a name that is a short form
    ("l_p_s", "short form 'lps'"),  # a short form that is a short form, and no longer form tells them apart
    ("iter", "short form 'iter'"),  # a name that is an exception's short form
    ("i_t_e_r_a_t_e", "name 'iterate'"),  # a short form that is a name
])
def test_a_strategy_that_clashes_is_refused(name, clash):
    with pytest.raises(ValueError, match=clash):
        register_loop_strategy(_strategy(name))
    assert name not in [strategy.name for strategy in loop_strategies()]


@pytest.mark.usefixtures("clean_registry")
def test_a_strategy_added_later_takes_the_longer_form_itself():
    register_loop_strategy(_strategy("linear_program_sampling"))
    register_loop_strategy(_strategy("lower_proof_search"))
    assert short_form("linear_program_sampling") == "lpsam"
    assert short_form("lower_proof_search") == "lowps"
    assert short_form("linear_program_search") == "lps"
    assert get_loop_strategy("lowps").name == "lower_proof_search"


def test_replacing_a_strategy_keeps_its_short_form(clean_registry):  # pylint: disable=unused-argument,redefined-outer-name
    register_loop_strategy(get_loop_strategy("lps"), replace=True)
    assert short_form("linear_program_search") == "lps"


@pytest.mark.parametrize("name, clash", [
    ("ce", "short form 'ce'"), ("c_e", "short form 'ce'"), ("strategies", "short form 'strategies'"),
    ("w_e_b", "name 'web'"), ("web", "already registered")])
def test_a_command_that_clashes_is_refused(name, clash):
    @click.command(name)
    def command() -> None:
        """A command."""

    before, forms = dict(cli.commands), cli.short_forms.items()
    try:
        with pytest.raises(ValueError, match=clash):
            cli.add_command(command)
        assert cli.commands == before and cli.short_forms.items() == forms
    finally:
        cli.commands = before
        cli.short_forms._short = forms  # pylint: disable=protected-access


def test_short_forms_refuse_a_clash_with_an_exception():
    forms = ShortForms("thing", {"long_name": "xy"})
    forms.add("long_name")
    with pytest.raises(ValueError, match="short form 'xy'"):
        forms.add("x_y")


# --- shell completion ---------------------------------------------------------------------------------------------

def _complete(args, incomplete):
    completer = ShellComplete(cli, {}, "prodigy", "_PRODIGY_COMPLETE")
    return [item.value for item in completer.get_completions(args, incomplete)]


def test_completion_offers_the_long_command_names():
    assert _complete([], "l") == ["linear_program_search", "loop_strategies"]
    assert _complete([], "c") == ["check_equality", "check_finite_occupation_subinvariant"]
    assert _complete([], "synth") == [] and _complete([], "strat") == []  # short forms are not offered


def test_completion_offers_the_strategy_names_after_the_loop_id():
    assert _complete(["analyze", "--loop"], "0=it") == ["0=iterate"]
    assert _complete(["main", "--loop"], "*=a") == ["*=auto", "*=ask_language_model_for_superinvariant",
                                                    "*=ask_language_model_for_subinvariant"]
    assert _complete(["analyze", "--loop"], "3=") == [f"3={strategy.name}" for strategy in loop_strategies()]
    assert _complete(["analyze", "--loop"], "li") == ["linear_program_search"]
    assert _complete(["analyze", "--loop"], "0=iter") == ["0=iterate"]  # not the short form itself
    assert _complete(["analyze", "--loop"], "0=iterate:it") == []  # no completion of parameters


def test_completion_works_after_a_command_typed_as_its_short_form():
    assert "--size" in _complete(["lps"], "--")


@pytest.mark.parametrize("words, cword, expected", [
    ("prodigy analyze --loop 0 = it", 5, ["plain,iterate"]),  # bash splits 0=it at '='
    ("prodigy analyze --loop 0 =", 4, [f"plain,={strategy.name}" for strategy in loop_strategies()]),
    ("prodigy analyze --loop li", 3, ["plain,linear_program_search"]),
])
def test_bash_completion_puts_words_split_at_equals_back_together(monkeypatch, words, cword, expected):
    monkeypatch.setitem(os.environ, "COMP_WORDS", words)
    monkeypatch.setitem(os.environ, "COMP_CWORD", str(cword))
    completer = get_completion_class("bash")(cli, {}, "prodigy", "_PRODIGY_COMPLETE")
    assert completer.complete().split("\n") == expected


@pytest.mark.parametrize("shell", ["bash", "zsh", "fish"])
def test_the_completion_script_is_generated(shell):
    result = CliRunner().invoke(cli, [], prog_name="prodigy", env={"_PRODIGY_COMPLETE": f"{shell}_source"})
    assert result.exit_code == 0 and "_PRODIGY_COMPLETE" in result.output


def test_the_gui_requests_accept_a_short_form():
    from prodigy.web.requests import prepare_request, validate_request  # pylint: disable=import-outside-toplevel
    request = {"source": GEOMETRIC, "decisions": {"0": {"strategy": "coi", "params": {"invariant": "x**2 + c"}}}}
    assert validate_request(request) == []
    assert prepare_request(request)["decisions"]["0"]["params"]["invariant"] == "x^2 + c"  # found as an expression
    assert validate_request({"source": GEOMETRIC, "decisions": {"0": {"strategy": "almfsup", "params": {}}}})
