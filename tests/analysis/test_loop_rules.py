"""
The proof rules for loops (``prodigy.analysis.loops.rules``, ``docs/source/loop-rules.md`` §3–§4) on a class of
loops: the geometric loops ``while (x == 1) { {x = 0} [p] {c = c + k} }`` from x = 1, c = 0, for random rational p and
steps k. Their occupation invariant is I = (x + p)/(1 - (1 - p)·c^k); the tests use it, its multiples and its iterates
to check each rule both ways, on both engines, and each rule's premise on the body with a body analysed too
imprecisely for it.
"""
import contextlib
import random
from fractions import Fraction
from types import SimpleNamespace

import pytest
import sympy

from prodigy.analysis.analyzer import frame_in
from prodigy.analysis.config import ForwardAnalysisConfig
from prodigy.analysis.context import ProgramState
from prodigy.analysis.instructionhandler.program_info import ProgramInfo
from prodigy.analysis.loops.api import Bound, Guarantee
from prodigy.analysis.loops.invariants.exact.candidate import step_of_candidate
from prodigy.analysis.loops.invariants.exact.fixed_point import bounds_of_fixed_point
from prodigy.analysis.loops.rules.common import BODY, FIXED_POINT, NON_NEGATIVE, RuleOutcome, SharedPremises
from prodigy.analysis.loops.rules.lower_bound_by_finite_subinvariant import (
    SUBINVARIANCE, lower_bound_by_finite_subinvariant, lower_bound_of_fixed_point)
from prodigy.analysis.loops.rules.lower_bound_by_iteration import (Iteration, OccupationTimes,
                                                                   iterate_to_lower_bound, lower_bound_by_iteration)
from prodigy.analysis.loops.rules.operators import OccupationStep, exit_part, occupation_time_step
from prodigy.analysis.loops.rules.upper_bound_by_superinvariant import (
    ORDER, SECOND_ORDER_FIXED_POINT, upper_bound_by_second_order_superinvariant, upper_bound_by_superinvariant,
    upper_bound_of_fixed_point)
from prodigy.analysis.session import AnalysisSession
from prodigy.distribution.distribution import NonFiniteMarginalError
from prodigy.distribution.measure import GFMeasure, function_of
from prodigy.distribution.values import Difference, Proven, Refuted, Undecided
from prodigy.analysis.loops.iteration import _Threshold
from prodigy.distribution.result import integer
from prodigy.language import parse_program
from prodigy.language.numeric import compare
from prodigy.language.ppy_parser import parse_ppy_expr
from tests.distribution.engines import ENGINES, skip_unless_installed
from tests.measures import measure, unproven
from tests.values_as_sympy import sym

VARIABLES = ("x", "c")


def _members(seed, count=3):
    rng = random.Random(seed)
    return [(Fraction(rng.randint(1, 4), rng.randint(5, 6)), rng.randint(1, 3)) for _ in range(count)]


class Geometric:
    """A member of the class, with its frame, loop, input and occupation invariant on ``engine``."""

    def __init__(self, engine, p, k):
        skip_unless_installed(engine)
        self.p, self.k = p, k
        source = f"x: nat;\nc: nat;\nwhile (x == 1) {{\n  {{ x = 0; }} [{p}] {{ c = c + {k}; }}\n}}\n"
        program = parse_program(source)
        self.config = ForwardAnalysisConfig(engine=engine)
        self.frame = frame_in(AnalysisSession.detached(self.config), ProgramInfo(program))
        self.loop = program.instructions[0]
        self.input = measure(self.gf("x"))
        self.no_violation = GFMeasure.empty(self.config.factory, *VARIABLES)

    def gf(self, text):
        return self.config.factory.parse(text, *VARIABLES)

    def invariant(self, factor="1"):
        return self.gf(f"({factor})*(x + {self.p})/(1 - (1 - {self.p})*c^{self.k})")

    def state(self):
        return ProgramState(self.input, self.no_violation)


def _analysed_with(monkeypatch, frame, kind):
    """Every sub-analysis in ``frame`` reports the guarantee ``kind``, as if inner loops of the body had been
    approximated so: the scope's kind is set after the analysis inside it ran."""
    original = frame.context.sub_analysis

    @contextlib.contextmanager
    def approximated(reason):
        with original(reason) as scope:
            yield scope
            scope.kind = kind

    monkeypatch.setattr(frame.context, "sub_analysis", approximated)


# -- the outcome of a rule ---------------------------------------------------------------------------------------------

@pytest.mark.parametrize("verdict, kind", [
    (Proven("shown"), Bound.UPPER),
    (Refuted("a witness", Difference("I - Ψ(I)", {"x": 0})), Bound.UNKNOWN),
    (Undecided("no rule applies"), Bound.UNKNOWN),
])
def test_if_proven_offers_the_guarantee_only_if_every_premise_is_proven(verdict, kind):
    offered = Guarantee(Bound.UPPER)
    outcome = RuleOutcome.if_proven({"first": Proven("yes"), "second": verdict}, offered, {"value": 1})
    assert outcome.guarantee.kind == kind and outcome.values == {"value": 1}
    if verdict.proven:
        assert outcome.failed is None and outcome.reason == ""
    else:
        status = "refuted" if verdict.refuted else "not proven"
        assert outcome.failed == "second" and outcome.reason == f"second is {status}: {verdict.reason}"
        assert outcome.verdicts["second"] is verdict  # the witness is kept


def test_if_proven_computes_a_lazy_guarantee_only_when_every_premise_is_proven():
    calls = []

    def offered():
        calls.append(1)
        return Guarantee(Bound.LOWER, 1)

    assert RuleOutcome.if_proven({"a": Undecided("no")}, offered).guarantee.kind == Bound.UNKNOWN and not calls
    assert RuleOutcome.if_proven({"a": Proven("yes")}, offered).guarantee == Guarantee(Bound.LOWER, 1) and calls


# -- the operators -----------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("engine", ENGINES)
@pytest.mark.parametrize("p, k", _members(1))
def test_the_invariant_is_the_fixed_point_of_the_occupation_time_step(engine, p, k):
    loop = Geometric(engine, p, k)
    invariant = loop.invariant()
    on_formula = step_of_candidate(loop.frame, loop.loop, loop.input, invariant)
    on_measure = occupation_time_step(loop.frame, loop.loop, loop.input, measure(invariant))
    assert on_formula.equation().proven and on_formula.body == on_measure.body == Bound.EXACT
    assert on_measure.image.is_equal(measure(invariant)).proven and on_measure.violation.is_zero().proven
    assert step_of_candidate(loop.frame, loop.loop, loop.input, loop.invariant("2")).equation().refuted


@pytest.mark.parametrize("engine", ENGINES)
def test_the_body_of_a_loop_that_starts_with_nothing_is_not_run(engine, monkeypatch):
    """⟦body⟧(0) = 0, so Ψ(0) = 0 exactly, whatever strategy a loop in the body has."""
    loop = Geometric(engine, "1/2", 0)
    monkeypatch.setattr(type(loop.frame), "run", lambda *_: pytest.fail("the body was run"))
    zero = loop.input.zero()
    step = occupation_time_step(loop.frame, loop.loop, zero, zero)
    assert step.image.is_literally_zero() and step.violation.is_literally_zero() and step.body == Bound.EXACT


@pytest.mark.parametrize("engine", ENGINES)
@pytest.mark.parametrize("p, k", _members(11, count=1))
@pytest.mark.parametrize("body", [Bound.LOWER, Bound.UPPER, Bound.UNKNOWN])
def test_a_step_with_an_approximated_body_refutes_no_candidate(monkeypatch, engine, p, k, body):
    loop = Geometric(engine, p, k)
    _analysed_with(monkeypatch, loop.frame, body)
    assert step_of_candidate(loop.frame, loop.loop, loop.input, loop.invariant("2")).equation().undecided


@pytest.mark.parametrize("engine", ENGINES)
@pytest.mark.parametrize("p, k", _members(2))
def test_the_two_forms_of_the_iteration_agree(engine, p, k):
    """⟨Ψ^N(0)⟩_¬G is the sum of the exited parts after N - 1 steps of the body (``step_where_guard_holds``)."""
    loop = Geometric(engine, p, k)
    for steps in range(1, 4):
        visits = OccupationTimes.zero(loop.input)
        for _ in range(steps):
            visits.step(loop.frame, loop.loop)
        iteration = Iteration.start(loop.loop, loop.state())
        iterate_to_lower_bound(loop.frame, loop.loop, iteration, lambda it, n=steps - 1: it.iterations >= n)
        assert visits.terminated(loop.loop) == iteration.terminated


# -- lower_bound_by_iteration ------------------------------------------------------------------------------------------

@pytest.mark.parametrize("engine", ENGINES)
@pytest.mark.parametrize("p, k", _members(3))
def test_iteration_gives_a_lower_bound_with_the_mass_inside_as_residual(engine, p, k):
    loop = Geometric(engine, p, k)
    iteration = Iteration.start(loop.loop, loop.state())
    result = iterate_to_lower_bound(loop.frame, loop.loop, iteration, lambda it: it.iterations >= 3)
    assert result.guarantee.kind == Bound.LOWER
    assert sympy.simplify(sym(result.guarantee.residual) - sympy.Rational(1 - p) ** 3) == 0
    assert result.values["remaining"] == result.guarantee.residual


@pytest.mark.parametrize("engine", ENGINES)
def test_iteration_is_exact_when_no_mass_is_left(engine):
    loop = Geometric(engine, Fraction(1), 1)
    iteration = Iteration.start(loop.loop, loop.state())
    result = iterate_to_lower_bound(loop.frame, loop.loop, iteration, lambda it: it.iterations >= 5)
    assert result.guarantee.kind == Bound.EXACT and iteration.iterations == 1


@pytest.mark.parametrize("scope_kind, kind", [(Bound.EXACT, Bound.LOWER), (Bound.LOWER, Bound.LOWER),
                                              (Bound.UPPER, Bound.UNKNOWN), (Bound.UNKNOWN, Bound.UNKNOWN)])
@pytest.mark.parametrize("remaining", ["1/8", "p ** 2"])
def test_iteration_needs_a_body_that_is_not_over_approximated(scope_kind, kind, remaining):
    """Iterates of an under-approximated body are below the exact iterates; of an over-approximated one, not."""
    result = lower_bound_by_iteration(parse_ppy_expr(remaining), scope_kind=scope_kind)
    assert result.guarantee.kind == kind
    assert result.failed == (None if kind == Bound.LOWER else BODY)
    exact = lower_bound_by_iteration(integer(0), scope_kind=scope_kind)
    assert exact.guarantee.kind == (Bound.EXACT if kind == Bound.LOWER else Bound.UNKNOWN)


def test_the_threshold_stops_on_an_infinite_captured_mass():
    """The guard of the threshold of ``iterate``: a captured mass whose marginal is not
    finite reaches every threshold."""
    def infinite():
        raise NonFiniteMarginalError("not finite")
    stop = _Threshold(Fraction(99, 100), None)
    iteration = SimpleNamespace(captured=SimpleNamespace(mass=infinite), iterations=0)
    assert stop(iteration) is True and not stop.capped
    assert stop.percent(iteration) == 100


# -- upper_bound_by_superinvariant -------------------------------------------------------------------------------------

@pytest.mark.parametrize("engine", ENGINES)
@pytest.mark.parametrize("p, k", _members(4))
def test_upper_bound_by_superinvariant(engine, p, k):
    """I and 2·I are superinvariants (Ψ(2I) = 2I - g); I/2 is not, and the order premise is refuted."""
    loop = Geometric(engine, p, k)
    for factor in ("1", "2"):
        result = upper_bound_by_superinvariant(loop.frame, loop.loop, loop.input, measure(loop.invariant(factor)))
        assert result.guarantee.kind == Bound.UPPER, [factor, result.verdicts]
        assert function_of(result.values["result"], "a test") == loop.invariant(factor).outside(loop.loop.cond)
    # a measure that is not proven to be one gets no guarantee
    result = upper_bound_by_superinvariant(loop.frame, loop.loop, loop.input, unproven(loop.invariant()))
    assert result.guarantee.kind == Bound.UNKNOWN and result.failed == NON_NEGATIVE
    result = upper_bound_by_superinvariant(loop.frame, loop.loop, loop.input, measure(loop.invariant("1/2")))
    assert result.guarantee.kind == Bound.UNKNOWN
    assert result.failed == ORDER and result.verdicts[ORDER].refuted


@pytest.mark.parametrize("engine", ENGINES)
@pytest.mark.parametrize("p, k", _members(7, count=1))
@pytest.mark.parametrize("scope_kind, kind", [(Bound.UPPER, Bound.UPPER), (Bound.LOWER, Bound.UNKNOWN),
                                              (Bound.UNKNOWN, Bound.UNKNOWN)])
def test_upper_bound_needs_a_body_that_is_not_under_approximated(monkeypatch, engine, p, k, scope_kind, kind):
    loop = Geometric(engine, p, k)
    _analysed_with(monkeypatch, loop.frame, scope_kind)
    result = upper_bound_by_superinvariant(loop.frame, loop.loop, loop.input, measure(loop.invariant("2")))
    assert result.guarantee.kind == kind
    assert result.failed == (None if kind == Bound.UPPER else BODY)


@pytest.mark.parametrize("engine", ENGINES)
@pytest.mark.parametrize("p, k", _members(8, count=2))
def test_the_upper_rule_checks_the_exit_part_at_one_for_a_formal_loop_body(monkeypatch, engine, p, k):
    """#393, taken over from the exact fixed point: with a formal loop body as the reason for the series identity,
    an exit part that is not proven to converge at 1 leaves no guarantee, and one that converges keeps the bound."""
    loop = Geometric(engine, p, k)
    candidate = GFMeasure.from_function(loop.invariant())
    result = exit_part(candidate, loop.loop.cond)
    step = OccupationStep(candidate, candidate.zero(), Bound.EXACT)
    for converges, kind in ((False, Bound.UNKNOWN), (True, Bound.UPPER)):
        monkeypatch.setattr("prodigy.analysis.loops.rules.upper_bound_by_superinvariant.exit_part_converges",
                            lambda *_, value=converges: value)
        premises = SharedPremises(candidate, step, Undecided("not decided"), None, "formal loop body")
        outcome = upper_bound_of_fixed_point(Proven("equal"), premises, loop.loop.cond)
        assert outcome.guarantee.kind == kind
        if not converges:
            assert outcome.failed == "exit part converges at 1" and str(result) in outcome.reason
    # another reason for the series identity needs no such premise
    premises = SharedPremises(candidate, step, Undecided("not decided"), None, "converges on the open unit polydisc")
    outcome = upper_bound_of_fixed_point(Proven("equal"), premises, loop.loop.cond)
    assert "exit part converges at 1" not in outcome.verdicts


# -- lower_bound_by_finite_subinvariant --------------------------------------------------------------------------------

@pytest.mark.parametrize("engine", ENGINES)
@pytest.mark.parametrize("p, k", _members(5))
def test_lower_bound_by_finite_subinvariant(engine, p, k):
    """I is a subinvariant that misses nothing; I/2 misses half of the mass; 2·I is no subinvariant."""
    loop = Geometric(engine, p, k)
    exact = lower_bound_by_finite_subinvariant(loop.frame, loop.loop, loop.input, measure(loop.invariant()))
    assert exact.guarantee.kind == Bound.EXACT and exact.verdicts[BODY].proven
    half = lower_bound_by_finite_subinvariant(loop.frame, loop.loop, loop.input, measure(loop.invariant("1/2")))
    assert half.guarantee.kind == Bound.LOWER
    assert sympy.simplify(sym(half.guarantee.residual) - sympy.Rational(1, 2)) == 0
    double = lower_bound_by_finite_subinvariant(loop.frame, loop.loop, loop.input, measure(loop.invariant("2")))
    assert double.guarantee.kind == Bound.UNKNOWN
    assert double.failed == SUBINVARIANCE and double.verdicts[SUBINVARIANCE].refuted


@pytest.mark.parametrize("engine", ENGINES)
@pytest.mark.parametrize("p, k", _members(10, count=1))
def test_the_residual_of_a_lossy_body_is_the_gap(engine, p, k):
    """``|Ψ(ν)| - |ν| <= |g| - |<ν>_¬G|``, because a body creates no mass, and strictly less if it loses some. The loop
    stops with p and is lost with (1 - p)/2: its occupation times miss nothing, and half of them half of the input."""
    skip_unless_installed(engine)
    program = parse_program(f"x: nat;\nc: nat;\nwhile (x == 1) {{ {{ x = 0; }} [{p}] "
                            f"{{ {{ abort; }} [1/2] {{ c = c + {k}; }} }} }}\n")
    config = ForwardAnalysisConfig(engine=engine)
    frame, loop = frame_in(AnalysisSession.detached(config), ProgramInfo(program)), program.instructions[0]
    start = measure(config.factory.parse("x", *VARIABLES))
    occupation = f"(x + {p})/(1 - (1 - {p})/2*c^{k})"
    whole, part = (measure(config.factory.parse(f"{factor}*{occupation}", *VARIABLES)) for factor in ("1", "1/2"))
    exact = lower_bound_by_finite_subinvariant(frame, loop, start, whole)
    assert exact.guarantee.kind == Bound.EXACT
    half = lower_bound_by_finite_subinvariant(frame, loop, start, part)
    assert half.guarantee.kind == Bound.LOWER and half.guarantee.residual is half.values["gap"]
    assert sympy.simplify(sym(half.guarantee.residual) - sympy.Rational(1, 2)) == 0
    assert compare(half.values["gap"], start.mass_difference(half.values["exit_part"])) == -1


@pytest.mark.parametrize("engine", ENGINES)
@pytest.mark.parametrize("p, k", _members(9, count=1))
@pytest.mark.parametrize("scope_kind", Bound.ALL)
def test_the_lower_rule_on_a_fixed_point_needs_an_exact_body(monkeypatch, engine, p, k, scope_kind):
    """Appendix A of ``design-measure.md``: an under-approximated body keeps I ⪯ Ψ(I) but underestimates the missing
    mass, an over-approximated one breaks I ⪯ Ψ(I); only an exactly analysed body gives the lower bound."""
    loop = Geometric(engine, p, k)
    _analysed_with(monkeypatch, loop.frame, scope_kind)
    premises = SharedPremises.decide(loop.frame, loop.loop, loop.input, measure(loop.invariant()))
    outcome = lower_bound_of_fixed_point(Proven("equal"), premises, loop.loop.cond)
    assert outcome.guarantee.kind == (Bound.EXACT if scope_kind == Bound.EXACT else Bound.UNKNOWN)
    assert outcome.failed == (None if scope_kind == Bound.EXACT else BODY)


# -- the pair on a fixed point -----------------------------------------------------------------------------------------

@pytest.mark.parametrize("engine", ENGINES)
@pytest.mark.parametrize("p, k", _members(6))
@pytest.mark.parametrize("factor, body, kind", [("1", Bound.EXACT, Bound.EXACT), ("2", Bound.EXACT, Bound.UNKNOWN),
                                                ("1", Bound.UPPER, Bound.UPPER), ("1", Bound.LOWER, Bound.UNKNOWN)])
def test_the_pair_on_a_fixed_point(monkeypatch, engine, p, k, factor, body, kind):
    """The pair decides the equation itself, on the measure it is given: a non-negative function that is no fixed point
    gets no guarantee, whatever a generator says about it."""
    loop = Geometric(engine, p, k)
    _analysed_with(monkeypatch, loop.frame, body)
    invariant = loop.invariant(factor)
    bounds = bounds_of_fixed_point(loop.frame, loop.loop, loop.input, invariant)
    assert bounds.guarantee.kind == kind
    assert function_of(bounds.result, "a test") == invariant.outside(loop.loop.cond)
    assert bounds.upper.verdicts[FIXED_POINT] is bounds.lower.verdicts[FIXED_POINT]
    assert bounds.upper.verdicts[FIXED_POINT].proven == (factor == "1")


# -- upper_bound_by_second_order_superinvariant ------------------------------------------------------------------------

_LOOP = """x: nat;
c: nat;
temp: nat;
while (x >= 1) {
    { x = 0; } [1/2] { c = c + 1; }
    temp = 0;
}
"""


def _invariant(probability):
    return parse_program(f"""x: nat;
c: nat;
temp: nat;
if (x >= 1) {{
    temp = geometric({probability});
    c = c + temp;
    x = 0;
    temp = 0;
}} else {{
    skip;
}}
""")


def _second_order_frame(engine):
    skip_unless_installed(engine)
    program = parse_program(_LOOP)
    config = ForwardAnalysisConfig(engine=engine)
    return frame_in(AnalysisSession.detached(config), ProgramInfo(program)), program.instructions[0]


@pytest.mark.parametrize("engine", ENGINES)
def test_upper_bound_by_second_order_superinvariant(engine):
    frame, loop = _second_order_frame(engine)
    proven = upper_bound_by_second_order_superinvariant(frame, loop, _invariant("1/2"))
    assert proven.guarantee.kind == Bound.UPPER and proven.failed is None
    wrong = upper_bound_by_second_order_superinvariant(frame, loop, _invariant("1/3"))
    assert wrong.guarantee.kind == Bound.UNKNOWN
    verdict = wrong.verdicts[SECOND_ORDER_FIXED_POINT]
    # a refutation needs a witness
    assert not verdict.proven
    assert verdict.refuted == (wrong.values.get("witness") is not None)


@pytest.mark.parametrize("engine", ENGINES)
@pytest.mark.parametrize("scope_kind, kind", [(Bound.UPPER, Bound.UPPER), (Bound.LOWER, Bound.UNKNOWN)])
def test_second_order_superinvariant_needs_a_body_that_is_not_under_approximated(monkeypatch, engine, scope_kind,
                                                                                kind):
    frame, loop = _second_order_frame(engine)
    _analysed_with(monkeypatch, frame, scope_kind)
    result = upper_bound_by_second_order_superinvariant(frame, loop, _invariant("1/2"))
    assert result.guarantee.kind == kind
    assert result.failed == (None if kind == Bound.UPPER else BODY)
