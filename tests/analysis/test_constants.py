"""
Constants (``const k = …;``) are substituted before the analysis (#593): a program that uses a constant is the
program with the constant's value in its place, at every place an expression can stand, on every engine, and its
results are printed with the value, never with the name of the constant.

Each place is a template with one slot ``{k}``; the program with ``const k = v;`` and ``k`` in the slot must give
the same result as the program with the literal ``v`` in the slot, for several values ``v``.
"""
import re

import pytest

from prodigy.analysis.config import ForwardAnalysisConfig
from prodigy.analysis.input_distribution import InputDistributionError
from prodigy.analysis.session import AnalysisSession
from prodigy.language import parse_program
from prodigy.language.check import check_program
from tests.distribution.engines import ENGINES, same, skip_unless_installed

# a template per place a constant can occur, and values that are admissible there
PLACES = {
    "probability": ("x: nat; {{x = 1;}} [{k}] {{x = 0;}} query Ex[x];", ["1/4", "2/3", "0.1", "1"]),
    "assignment": ("x: nat; x = unif(0, 2); x = x + {k}; query Ex[x];", ["0", "3", "7"]),
    "guard": ("x: nat; x = unif(0, 5); if (x < {k}) {{ x = 0; }} query Ex[x];", ["0", "2", "6"]),
    "observation": ("x: nat; x = unif(0, 5); observe(x >= {k}); query Ex[x];", ["1", "3", "5"]),
    "probability query": ("x: nat; x = unif(0, 5); query Pr[x < {k}];", ["0", "2", "4"]),
    "expectation query": ("x: nat; x = unif(0, 5); query Ex[{k} * x];", ["0", "2", "1/3"]),
    "distribution argument": ("x: nat; x = unif(1, {k}); query Ex[x];", ["1", "4", "9"]),
    "probability argument": ("x: nat; x = geometric({k}); query Ex[x];", ["1/2", "1/5", "0.25"]),
    "loop body": ("x: nat; loop(3) {{ {{x = x + {k};}} [1/2] {{skip;}} }} query Ex[x];", ["1", "2"]),
    "function body": ("x: nat; def f() -> nat {{ y: nat; y = {k}; return y; }} x = f(); query Ex[x];",
                      ["0", "2", "5"]),
    "function result": ("x: nat; def f() -> nat {{ y: nat; y = bernoulli(1/2); return y + {k}; }} x = f(); "
                        "query Ex[x];", ["0", "3"]),
}

CASES = [pytest.param(place, value, id=f"{place}-{value}")
         for place, (_, values) in PLACES.items() for value in values]


def _run(source: str, engine, input_distribution=None):
    skip_unless_installed(engine)
    config = ForwardAnalysisConfig(engine=engine)
    return AnalysisSession(parse_program(source), source=source, config=config, input_distribution=input_distribution,
                           capture_output=True).run().to_json()


def _values(result):
    assert result["status"] == "ok", result.get("error")
    return [query["value"] for query in result["queries"]]


@pytest.mark.parametrize("engine", ENGINES)
@pytest.mark.parametrize("place, value", CASES)
def test_a_constant_is_its_value(engine, place, value):
    template, _ = PLACES[place]
    with_literal = _values(_run(template.format(k=value), engine))
    named = _run(f"const k = {value};\n" + template.format(k="k"), engine)
    with_constant = _values(named)
    assert len(with_constant) == len(with_literal)
    for constant_value, literal_value in zip(with_constant, with_literal):
        assert same(constant_value, literal_value), (constant_value, literal_value)
    # results and queries are printed with the value
    for query in named["queries"]:
        assert not _names_k(query["expr"]) and not _names_k(query["value"]), query


def _names_k(text: str) -> bool:
    return re.search(r"\bk\b", text) is not None


@pytest.mark.parametrize("place", PLACES)
def test_every_place_is_substituted_in_the_parsed_program(place):
    template, values = PLACES[place]
    program = parse_program(f"const k = {values[-1]};\n" + template.format(k="k"))
    assert not _names_k(" ".join(str(instr) for instr in program.instructions))
    for function in program.functions.values():
        assert not _names_k(" ".join(map(str, function.instructions)) + " " + str(function.returns))


@pytest.mark.parametrize("engine", ENGINES)
@pytest.mark.parametrize("value", ["2", "3/2", "1.5"])
@pytest.mark.parametrize("template", ["x: nat; {{x = 1;}} [{k}] {{x = 0;}} query Ex[x];",
                                      "x: nat; x = bernoulli({k}); query Ex[x];",
                                      "x: nat; x = geometric({k}); query Ex[x];"])
def test_a_constant_probability_outside_the_unit_interval_is_rejected_like_a_literal(engine, value, template):
    literal = _run(template.format(k=value), engine)
    named = _run(f"const k = {value};\n" + template.format(k="k"), engine)
    assert literal["status"] == "error"
    assert named["status"] == "error"
    assert named["error"]["type"] == literal["error"]["type"]
    assert named["error"]["message"] == literal["error"]["message"]


@pytest.mark.parametrize("engine", ENGINES)
@pytest.mark.parametrize("first, second, expected", [("1/2", "k0 / 2", "1/4"), ("3", "k0 * k0 - 1", "8"),
                                                     ("1/3", "1 - k0", "2/3")])
def test_a_constant_defined_by_earlier_constants(engine, first, second, expected):
    source = f"const k0 = {first}; const k1 = {second}; x: nat; x = 1; query Ex[x * k1];"
    assert same(_values(_run(source, engine))[0], expected)


@pytest.mark.parametrize("engine", ENGINES)
@pytest.mark.parametrize("definition, expected", [("p / 2", "p/2"), ("1 - p", "1 - p"), ("p * p", "p**2")])
def test_a_constant_defined_by_a_parameter_stays_symbolic(engine, definition, expected):
    source = f"param p: real; const k = {definition}; x: nat; {{x = 1;}} [k] {{x = 0;}} query Ex[x];"
    assert same(_values(_run(source, engine))[0], expected)


@pytest.mark.parametrize("source, message", [
    ("const a = b; const b = 1/2;", "Constant is not yet defined"),
    ("const a = b; const b = a;", "Constant is not yet defined"),
    ("x: nat; const a = x;", "not a constant"),
])
def test_an_ill_defined_constant_is_still_rejected(source, message):
    failure = check_program(parse_program(source))
    assert failure is not None and message in failure.message


@pytest.mark.parametrize("engine", ENGINES)
@pytest.mark.parametrize("value", ["1/3", "1/2", "0.2"])
def test_a_constant_in_the_input_distribution(engine, value):
    source = f"const k = {value}; x: nat; x = x + 1; query Ex[x];"
    literal = _values(_run(source, engine, input_distribution=f"{value}*x + (1 - {value})"))
    named = _values(_run(source, engine, input_distribution="k*x + (1 - k)"))
    assert same(named[0], literal[0])


@pytest.mark.parametrize("engine", ENGINES)
def test_a_constant_that_makes_the_input_no_distribution_is_refused(engine):
    result = _run("const k = 2; x: nat; query Ex[x];", engine, input_distribution="k*x + (1 - k)")
    assert result["status"] == "error"
    assert result["error"]["type"] == InputDistributionError.__name__
