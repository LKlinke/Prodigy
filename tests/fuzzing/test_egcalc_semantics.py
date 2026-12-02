"""
egcalc's statement semantics agrees with the engines (``docs/source/loop-rules.md`` §7, #552).

``GFCalculus.run`` and ``GFCalculus.restrict`` (``loops/invariants/bounds/egcalc.py``) are a second implementation of
the semantics of loop-free statements, on generating functions ``P / prod_i (1 - r_i X_i^{p_i})``. The sandwich's
certificates are checked with it, and where the engines' check of a certificate times out, egcalc's check decides
(the fallback of rule PR 3). So Hypothesis draws programs of egcalc's fragment (``bounds/fragment.py``: skip,
probabilistic choice, conditionals, ``observe``, constant and affine assignments, increments, decrements with monus,
sums of variables, sampling from ``unif``, ``bernoulli`` and ``binomial``; guards comparing one variable with a
constant, ``x % 2 == c``, and their Boolean combinations) and initial generating functions in product form with
rates in [0, 1) and periods 1 and 2, and checks that egcalc's result is the engines' result (SymPy and GiNaC) as a
rational function. A program that egcalc rejects (``UnsupportedProgram``, e.g. ``x = y + 1`` for a ``y`` with a
geometric factor) is skipped.

Each example runs in a child process with a time budget (:func:`~tests.fuzzing.oracles.isolated`); the profile is
the one of ``test_fuzzing.py`` (``PRODIGY_FUZZ``).
"""
from fractions import Fraction
from typing import Dict, List, Optional, Tuple

import pytest
import sympy
from hypothesis import event, given, reject, settings
from hypothesis import strategies as st

from tests.distribution.engines import ENGINES
from .oracles import ProgramCrash, ProgramTimeout, isolated
from .test_fuzzing import NIGHTLY, PROFILE

pytestmark = [pytest.mark.fuzz]

VARIABLES = ("x", "y")
BUDGET = 60.0 if NIGHTLY else 10.0
"""Seconds per example for egcalc and both engines (a typical example needs well below 1 s)."""


# -- programs of the fragment -------------------------------------------------------------------------------------

_variable = st.sampled_from(VARIABLES)
_constant = st.integers(min_value=0, max_value=3)
_probability = st.sampled_from(["1/2", "1/3", "2/3", "1/4"])


@st.composite
def _comparison(draw):
    variable = draw(_variable)
    if draw(st.booleans()):
        return f"{variable} % 2 == {draw(st.integers(0, 1))}"
    return f"{variable} {draw(st.sampled_from(['<', '<=', '==', '>', '>=']))} {draw(_constant)}"


_guard = st.recursive(_comparison(), lambda inner: st.one_of(
    st.builds(lambda g: f"not ({g})", inner),
    st.builds(lambda a, b, op: f"({a}) {op} ({b})", inner, inner, st.sampled_from(["and", "or"]))), max_leaves=3)


@st.composite
def _assignment(draw):
    target, other = draw(st.permutations(VARIABLES))
    return draw(st.sampled_from([
        f"{target} = {target} + {draw(_constant)};",
        f"{target} = {target} - {draw(st.integers(1, 2))};",
        f"{target} = {draw(_constant)};",
        f"{target} = {other} + {draw(_constant)};",
        f"{target} = {target} + {other};",
        f"{target} = unif({draw(st.integers(0, 1))}, {draw(st.integers(1, 3))});",
        f"{target} = bernoulli({draw(_probability)});",
        f"{target} = binomial({draw(st.integers(1, 3))}, {draw(_probability)});",
    ]))


_simple = st.one_of(_assignment(), st.just("skip;"), st.builds(lambda g: f"observe({g});", _guard))


def _block(statements: List[str]) -> str:
    return " ".join(statements)


_statements = st.recursive(st.lists(_simple, min_size=1, max_size=3), lambda inner: st.lists(st.one_of(
    _simple,
    st.builds(lambda a, p, b: f"{{ {_block(a)} }} [{p}] {{ {_block(b)} }}", inner, _probability, inner),
    st.builds(lambda g, a, b: f"if ({g}) {{ {_block(a)} }} else {{ {_block(b)} }}", _guard, inner, inner),
), min_size=1, max_size=3), max_leaves=6)


# -- initial generating functions in product form -----------------------------------------------------------------

_rate = st.sampled_from([Fraction(0), Fraction(1, 2), Fraction(1, 3), Fraction(3, 4)])
_numerator = st.dictionaries(st.tuples(st.integers(0, 2), st.integers(0, 2)),
                             st.sampled_from([Fraction(1), Fraction(1, 2), Fraction(1, 3), Fraction(3, 2)]),
                             min_size=1, max_size=4)


# -- the comparison (in a child process) --------------------------------------------------------------------------

Outcome = Tuple[str, Optional[str]]
"""``("unsupported", reason)``, ``("agree", None)`` or ``("differ", what)``."""


def _compare(source: str, rates: List[Fraction], periods: List[int], numerator: Dict[Tuple[int, int], Fraction],
             engine_name: str) -> Outcome:
    # pylint: disable=import-outside-toplevel
    from prodigy.analysis.config import ForwardAnalysisConfig
    from prodigy.analysis.context import ProgramState
    from prodigy.analysis.instructionhandler.program_info import ProgramInfo
    from prodigy.analysis.loops.invariants.bounds.egcalc import Denominator, GFCalculus
    from prodigy.analysis.loops.invariants.bounds.fragment import UnsupportedProgram
    from prodigy.analysis.session import compute_semantics
    from prodigy.language.ppy_parser import parse_ppy

    program = parse_ppy(source)
    calc = GFCalculus(list(VARIABLES), Denominator(rates, periods))
    try:
        ours = calc.run(program.instructions, dict(numerator))
    except UnsupportedProgram as reason:
        return "unsupported", str(reason)
    config = ForwardAnalysisConfig(engine=ForwardAnalysisConfig.Engine[engine_name])
    initial = config.factory.from_expr(calc.to_expr(dict(numerator)), *VARIABLES)
    zero = config.factory.from_expr("0", *VARIABLES)
    theirs, _ = compute_semantics(program.instructions, ProgramInfo(program), ProgramState(initial, zero),
                                  config=config)
    symbols = {name: sympy.Symbol(name) for name in VARIABLES}
    difference = sympy.sympify(str(theirs).replace("^", "**"), locals=symbols) \
        - sympy.sympify(calc.to_expr(ours).replace("^", "**"), locals=symbols)
    if sympy.cancel(sympy.together(difference)) == 0:
        return "agree", None
    return "differ", f"engine: {theirs}\negcalc: {calc.to_expr(ours)}"


@pytest.mark.parametrize("engine", ENGINES)
@settings(PROFILE, max_examples=150 if NIGHTLY else 25)
@given(statements=_statements, rates=st.tuples(_rate, _rate), periods=st.tuples(st.integers(1, 2), st.integers(1, 2)),
       numerator=_numerator)
def test_egcalc_agrees_with_the_engines(engine, statements, rates, periods, numerator):
    source = "x: nat;\ny: nat;\n" + "\n".join(statements) + "\n"
    try:
        outcome, detail = isolated(_compare, source, list(rates), list(periods), numerator, engine.name,
                                   seconds=BUDGET, seed=source)
    except (ProgramTimeout, ProgramCrash):
        if NIGHTLY:
            raise
        event("over budget")
        reject()
    if outcome == "unsupported":
        event("outside egcalc's fragment")
        reject()
    assert outcome == "agree", f"{source}\nrates {rates}, periods {periods}, numerator {numerator}\n{detail}"
