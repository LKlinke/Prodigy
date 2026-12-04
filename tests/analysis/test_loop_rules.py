"""
The proof rules for loops (``prodigy.analysis.loops.rules``, ``docs/source/loop-rules.md`` §3–§4) on a class of
loops: the geometric loops ``while (x == 1) { {x = 0} [p] {c = c + k} }`` from x = 1, c = 0, for random rational p and
steps k. Their EVT invariant is I = (x + p)/(1 - (1 - p)·c^k); the tests use it, its multiples and its iterates to check
each rule both ways, on both engines.
"""
import random
from fractions import Fraction
from types import SimpleNamespace

import pytest
import sympy

from prodigy.analysis.analyzer import frame_in
from prodigy.analysis.config import ForwardAnalysisConfig
from prodigy.analysis.context import ProgramState
from prodigy.analysis.instructionhandler.program_info import ProgramInfo
from prodigy.analysis.loops.api import Bound
from prodigy.analysis.loops.rules.common import EXACT_FIXED_POINT, KLEENE, LOWER_INDUCTION, PARK, Obligation, body_allows
from prodigy.analysis.loops.rules.exact_fixed_point import EQUAL, FixedPoint, exact_fixed_point
from prodigy.analysis.loops.rules.kleene import Iteration, VisitingTimes, kleene
from prodigy.analysis.loops.rules.lower_induction import SUBINVARIANCE, lower_induction
from prodigy.analysis.loops.rules.operators import evt_operator, exit_part
from prodigy.analysis.loops.rules.park import park, park_program
from prodigy.analysis.session import AnalysisSession
from prodigy.distribution.distribution import NonFiniteMarginalError
from prodigy.analysis.loops.unrolling import _Threshold
from prodigy.language import parse_program
from tests.distribution.engines import ENGINES, skip_unless_installed

VARIABLES = ("x", "c")


def _members(seed, count=3):
    rng = random.Random(seed)
    return [(Fraction(rng.randint(1, 4), rng.randint(5, 6)), rng.randint(1, 3)) for _ in range(count)]


class Geometric:
    """A member of the class, with its frame, loop, input and EVT invariant on ``engine``."""

    def __init__(self, engine, p, k):
        skip_unless_installed(engine)
        self.p, self.k = p, k
        source = f"x: nat;\nc: nat;\nwhile (x == 1) {{\n  {{ x = 0; }} [{p}] {{ c = c + {k}; }}\n}}\n"
        program = parse_program(source)
        self.config = ForwardAnalysisConfig(engine=engine)
        self.frame = frame_in(AnalysisSession.detached(self.config), ProgramInfo(program))
        self.loop = program.instructions[0]
        self.input = self.gf("x")

    def gf(self, text):
        return self.config.factory.from_expr(text, *VARIABLES)

    def invariant(self, factor="1"):
        return self.gf(f"({factor})*(x + {self.p})/(1 - (1 - {self.p})*c^{self.k})")

    def state(self):
        return ProgramState(self.input, self.gf("0"))


def test_body_allows():
    """The table of §4: the upper rules stay sound with an over-approximated body, the lower ones with an
    under-approximated one, the exact fixed point needs an exact body."""
    assert [body_allows(PARK, kind) for kind in Bound.ALL] == [True, False, True, False]
    assert [body_allows(LOWER_INDUCTION, kind) for kind in Bound.ALL] == [True, True, False, False]
    assert [body_allows(KLEENE, kind) for kind in Bound.ALL] == [True, True, False, False]
    assert [body_allows(EXACT_FIXED_POINT, kind) for kind in Bound.ALL] == [True, False, False, False]


@pytest.mark.parametrize("engine", ENGINES)
@pytest.mark.parametrize("p, k", _members(1))
def test_the_invariant_is_the_fixed_point_of_psi(engine, p, k):
    loop = Geometric(engine, p, k)
    invariant = loop.invariant()
    assert evt_operator(loop.frame, loop.loop, loop.input, invariant).is_equal(invariant).proven


@pytest.mark.parametrize("engine", ENGINES)
@pytest.mark.parametrize("p, k", _members(2))
def test_the_two_forms_of_the_kleene_iteration_agree(engine, p, k):
    """⟨Ψ^N(0)⟩_¬G is the sum of the exited parts after N - 1 steps of the body (``operators.loop_step``)."""
    loop = Geometric(engine, p, k)
    for steps in range(1, 4):
        visits = VisitingTimes.zero(loop.input, loop.gf("0"))
        for _ in range(steps):
            visits.step(loop.frame, loop.loop)
        iteration = Iteration.start(loop.loop, loop.state())
        kleene(loop.frame, loop.loop, iteration, lambda it, n=steps - 1: it.iterations >= n)
        assert visits.terminated(loop.loop) == iteration.terminated


@pytest.mark.parametrize("engine", ENGINES)
@pytest.mark.parametrize("p, k", _members(3))
def test_kleene_gives_a_lower_bound_with_the_mass_inside_as_residual(engine, p, k):
    loop = Geometric(engine, p, k)
    iteration = Iteration.start(loop.loop, loop.state())
    result = kleene(loop.frame, loop.loop, iteration, lambda it: it.iterations >= 3)
    assert result.guarantee.kind == Bound.LOWER
    assert sympy.simplify(result.guarantee.residual - sympy.Rational(1 - p) ** 3) == 0


@pytest.mark.parametrize("engine", ENGINES)
def test_kleene_is_exact_when_no_mass_is_left(engine):
    loop = Geometric(engine, Fraction(1), 1)
    iteration = Iteration.start(loop.loop, loop.state())
    result = kleene(loop.frame, loop.loop, iteration, lambda it: it.iterations >= 5)
    assert result.guarantee.kind == Bound.EXACT and iteration.iterations == 1


def test_mass_threshold_stops_on_an_infinite_captured_mass():
    """The guard of ``mass_threshold``: a captured mass whose marginal is not finite reaches every threshold."""
    def infinite():
        raise NonFiniteMarginalError("not finite")
    stop = _Threshold(Fraction(99, 100), None)
    iteration = SimpleNamespace(captured=SimpleNamespace(get_probability_mass=infinite), iterations=0)
    assert stop(iteration) is True and not stop.capped
    assert stop.percent(iteration) == 100


@pytest.mark.parametrize("engine", ENGINES)
@pytest.mark.parametrize("p, k", _members(4))
def test_park_on_psi(engine, p, k):
    """I and 2·I are pre-fixed points (Ψ(2I) = 2I - g); I/2 is not, and the order obligation is refuted."""
    loop = Geometric(engine, p, k)
    for factor in ("1", "2"):
        result = park(loop.frame, loop.loop, loop.input, loop.invariant(factor))
        assert result.guarantee.kind == Bound.UPPER, [factor, result.evidence.obligations]
        assert result.evidence.data["result"] == exit_part(loop.invariant(factor), loop.loop.cond)
    result = park(loop.frame, loop.loop, loop.input, loop.invariant("1/2"))
    assert result.guarantee.kind == Bound.UNKNOWN
    assert result.evidence.failed.name == "leq(Ψ(I), I)" and result.evidence.failed.verdict is False


@pytest.mark.parametrize("engine", ENGINES)
@pytest.mark.parametrize("p, k", _members(5))
def test_lower_induction(engine, p, k):
    """I is a sub-invariant that misses nothing; I/2 misses half of the mass; 2·I is no sub-invariant."""
    loop = Geometric(engine, p, k)
    exact = lower_induction(loop.frame, loop.loop, loop.input, loop.invariant())
    assert exact.guarantee.kind == Bound.EXACT
    half = lower_induction(loop.frame, loop.loop, loop.input, loop.invariant("1/2"))
    assert half.guarantee.kind == Bound.LOWER and sympy.simplify(half.guarantee.residual - sympy.Rational(1, 2)) == 0
    double = lower_induction(loop.frame, loop.loop, loop.input, loop.invariant("2"))
    assert double.guarantee.kind == Bound.UNKNOWN
    assert double.evidence.failed.name == SUBINVARIANCE and double.evidence.failed.verdict is False


@pytest.mark.parametrize("engine", ENGINES)
@pytest.mark.parametrize("p, k", _members(6))
def test_exact_fixed_point(engine, p, k):
    loop = Geometric(engine, p, k)
    invariant = loop.invariant()
    result = exit_part(invariant, loop.loop.cond)
    for verdict, scope, kind in ((True, Bound.EXACT, Bound.EXACT), (None, Bound.EXACT, Bound.UNKNOWN),
                                 (True, Bound.UPPER, Bound.UPPER), (True, Bound.LOWER, Bound.UNKNOWN)):
        check = exact_fixed_point(loop.frame, loop.loop, FixedPoint(invariant, result, Obligation(EQUAL, verdict), scope))
        assert check.guarantee.kind == kind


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


@pytest.mark.parametrize("engine", ENGINES)
def test_park_on_phi(engine):
    skip_unless_installed(engine)
    program = parse_program(_LOOP)
    config = ForwardAnalysisConfig(engine=engine)
    frame = frame_in(AnalysisSession.detached(config), ProgramInfo(program))
    proven = park_program(frame, program.instructions[0], _invariant("1/2"))
    assert proven.guarantee.kind == Bound.UPPER and proven.evidence.failed is None
    wrong = park_program(frame, program.instructions[0], _invariant("1/3"))
    assert wrong.guarantee.kind == Bound.UNKNOWN
    obligation = wrong.evidence.obligations[0]
    # a refutation needs a witness
    assert obligation.verdict is not True
    assert (obligation.verdict is False) == (wrong.evidence.data.get("witness") is not None)
