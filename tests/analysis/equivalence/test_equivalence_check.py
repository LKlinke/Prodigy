import pytest
import sympy
from prodigy.language.ast import Program
from prodigy.language.compiler import compile_program

from tests.analysis.semantics import config_and_analyzer
from prodigy.analysis.config import ForwardAnalysisConfig
from prodigy.analysis.loops.invariants.second_order import Different, Equal, check_equivalence
from prodigy.analysis.session import AnalysisSession
from prodigy.language.operations import second_order_step
from tests.distribution.engines import ENGINES, ENGINES_THAT_INTEGRATE, skip_unless_installed
from tests.examples.catalog import in_category


@pytest.mark.parametrize("engine", ENGINES)
def test_equivalence_check_geometric_sampler(engine):
    prog = compile_program("""
x: nat;
c: nat;
temp: nat;

while (x >= 1) {
    {
        x = 0;
    } [1/2] {
        c = c + 1;
    }
    temp = 0;
}""")
    assert isinstance(prog, Program)

    inv = compile_program("""
x: nat;
c: nat;
temp: nat;

if (x >= 1) {
    temp = geometric(1/2);
    c = c + temp;
    x = 0;
    temp = 0;
} else {
    skip;
}""")
    assert isinstance(inv, Program)

    phi_inv = second_order_step(prog, inv)
    answer = check_equivalence(phi_inv, inv, *config_and_analyzer(ForwardAnalysisConfig(engine=engine)))
    assert answer == Equal([])


@pytest.mark.parametrize("engine", ENGINES)
def test_equivalence_check_parameter(engine):
    prog = compile_program("""
x: nat;
c: nat;
temp: nat;
param p: real;

while (x >= 1) {
    {
        x = 0;
    } [1.0 - p] {
        c = c + 1;
    }
    temp = 0;
}""")
    assert isinstance(prog, Program)

    inv = compile_program("""
x: nat;
c: nat;
temp: nat;
param p: real;

if (x >= 1) {
    temp = geometric(p);
    c = c + temp;
    x = 0;
    temp = 0;
} else {
    skip;
}""")
    assert isinstance(inv, Program)

    phi_inv = second_order_step(prog, inv)
    answer = check_equivalence(phi_inv, inv, *config_and_analyzer(ForwardAnalysisConfig(engine=engine)))
    assert isinstance(answer, Equal)
    subs = answer.constraints
    assert len(subs) == 1
    assert sympy.S(subs[0][sympy.S('p')]) == sympy.S('0.5') or sympy.S(subs[0][sympy.S('p')]) == sympy.S('1/2')


@pytest.mark.parametrize(
    "engine",
    [ForwardAnalysisConfig.Engine.GINAC, ForwardAnalysisConfig.Engine.SYMPY]
)
@pytest.mark.parametrize("use", in_category("equivalence", "loop_free"), ids=lambda use: use.id)
def test_equivalence_loop_free_benchmarks(engine, use):
    # Compile the program and its counterpart to program objects
    prog1 = compile_program(use.program.source(), path=str(use.program.path))
    prog2 = compile_program(use.other.read_text(encoding="utf-8"), path=str(use.other))

    assert (isinstance(prog1, Program))
    assert (isinstance(prog2, Program))

    # Run the main program
    answer = check_equivalence(prog1, prog2, *config_and_analyzer(ForwardAnalysisConfig(engine=engine)))
    assert answer == Equal([])

def _loopy_invariants(use) -> tuple[str, list[str]]:
    """The loop-free counterpart of a loopy example (its use's ``other``) and the invariants for its loops.

    A program with several loops has one invariant per loop, in the order the analysis asks for them
    (``invariants`` of the use, ``docs/source/examples.md``); for nested loops the invariant of the
    outermost loop is the counterpart.
    """
    assert use.other is not None, f"no counterpart for {use.id}"
    return str(use.other), [str(path) for path in use.invariants] or [str(use.other)]


NEEDS_AN_INTEGRAL = {"gamblers_ruin/equivalence"}
"""Benchmarks whose invariant has a probability that reads program variables with infinitely many values
(``[x / n]``): weighting with it needs an integral, which the GiNaC engine declines until #613 (#611)."""


@pytest.mark.slow
@pytest.mark.parametrize(
    "engine",
    [ForwardAnalysisConfig.Engine.GINAC, ForwardAnalysisConfig.Engine.SYMPY]
)
@pytest.mark.parametrize("use", in_category("equivalence", "loopy"), ids=lambda use: use.id)
def test_equivalence_loopy_benchmarks(request, monkeypatch, engine, use):
    if use.known_issue:
        pytest.skip(use.known_issue)
    if engine == ForwardAnalysisConfig.Engine.GINAC and use.id in NEEDS_AN_INTEGRAL:
        request.applymarker(pytest.mark.xfail(strict=True, reason="the GiNaC engine integrates from #613 on"))
    source = use.program.source()
    counterpart, invariants = _loopy_invariants(use)
    with open(counterpart, "r", encoding="utf-8") as f:
        other_source = f.read()

    prog1 = compile_program(source, syntax="ppy")
    prog2 = compile_program(other_source, syntax="ppy")
    assert isinstance(prog1, Program)
    assert isinstance(prog2, Program)

    # The analysis asks for every loop: strategy 1 (invariant), then the invariant file, which is
    # read in the syntax of the program (as by `prodigy check_equality`).
    inputs = iter([reply for invariant in invariants for reply in ("2", invariant)])
    with monkeypatch.context() as m:
        m.setattr("builtins.input", lambda _: next(inputs))
        answer = check_equivalence(prog1, prog2, *config_and_analyzer(ForwardAnalysisConfig(engine=engine)))

    assert next(inputs, None) is None, "not every invariant was used"
    assert answer == Equal([])


@pytest.mark.parametrize(
    "engine",
    [ForwardAnalysisConfig.Engine.GINAC, ForwardAnalysisConfig.Engine.SYMPY]
)
def test_equivalence_fail(engine):
    prog1 = compile_program("""
x: nat;
x = geometric(1/2);""")

    prog2 = compile_program("""
x: nat;
x = unif(1, 6);""")

    assert(isinstance(prog1, Program))
    assert(isinstance(prog2, Program))

    answer = check_equivalence(prog1, prog2, *config_and_analyzer(ForwardAnalysisConfig(engine=engine)))
    assert not isinstance(answer, Equal)


@pytest.mark.parametrize("engine", ENGINES)
def test_equivalence_check_decrement_under_guard(engine):
    # Issue #143: in the second-order generating functions of the equivalence check, the marginal of `n` diverges,
    # so the check for negative values of `n := n-1` has to be decided on the joint function.
    skip_unless_installed(engine)
    prog = compile_program("""
n: nat;

m: nat;

tmp: nat;
while (0 < n) {
    tmp = unif(1, 6);
    m = m + tmp;
    tmp = 0;
    n = n - 1;
}""")
    assert isinstance(prog, Program)

    inv = compile_program("""
n: nat;

m: nat;

tmp: nat;
if (0 < n) {
    tmp = iid(unif(1, 6), n);
    m = m + tmp;
    n = 0;
    tmp = 0;
} else {
    skip;
}""")
    assert isinstance(inv, Program)

    answer = check_equivalence(second_order_step(prog, inv), inv, *config_and_analyzer(ForwardAnalysisConfig(engine=engine)))
    assert answer == Equal([])


GAMBLER = """x: nat;

n: nat;
while (x > 0 and x < n) {
    {
        x = x - 1;
    } [1/2] {
        x = x + 1;
    }
}
"""


@pytest.mark.parametrize("engine", ENGINES)
@pytest.mark.parametrize('loop, invariant, expected', [
    # the guard x < n compares two variables of the second-order distribution, which has infinite mass
    pytest.param("""x: nat;
n: nat;
while (x > 0 and x < n) {
    x = x - 1;
}""",
                 """x: nat;
n: nat;
if (x > 0 and x < n) {
    x = 0;
} else {
    skip;
}""", True, id="decrement"),
    pytest.param(GAMBLER, """x: nat;
n: nat;
if (n > 0 and x < n) {
    {
        x = 0;
    } [1/2] {
        x = n;
    }
} else {
    skip;
}""",
                 False, id="gambler-wrong-invariant"),
])
def test_equivalence_check_compares_two_variables_formally(engine, loop, invariant, expected):
    # Issue #366: x < n on the second-order generating function is filtered as a formal power series
    skip_unless_installed(engine)
    prog, inv = compile_program(loop), compile_program(invariant)
    assert isinstance(prog, Program) and isinstance(inv, Program)
    answer = check_equivalence(second_order_step(prog, inv), inv, *config_and_analyzer(ForwardAnalysisConfig(engine=engine)))
    assert isinstance(answer, Equal if expected else Different)


@pytest.mark.slow
@pytest.mark.parametrize("engine", ENGINES_THAT_INTEGRATE)
@pytest.mark.parametrize('branches, expected, witness', [
    # from x the walk reaches n with probability x/n (#366)
    pytest.param("""{
    x = n;
} [x / n] {
    x = 0;
}""", True, [], id="equivalent"),
    # swapped branches: from x = 0 and n = 1 the loop keeps x = 0, the counterpart sets x = 1
    pytest.param("""{
    x = 0;
} [x / n] {
    x = n;
}""", False, {"x": 0, "n": 1}, id="swapped"),
])
def test_equivalence_check_gambler_with_the_probability_x_over_n(engine, branches, expected, witness):
    # Issue #237: the probability x/n of two variables with infinitely many values is the operator
    # θ_x followed by 1/θ_n on the second-order generating function
    skip_unless_installed(engine)
    prog = compile_program(GAMBLER)
    inv = compile_program(f"x: nat; n: nat; if (n > 0 and x < n) {{ {branches} }} else {{ skip; }}")
    assert isinstance(prog, Program) and isinstance(inv, Program)
    answer = check_equivalence(second_order_step(prog, inv), inv, *config_and_analyzer(ForwardAnalysisConfig(engine=engine)))
    assert isinstance(answer, Equal if expected else Different)
    assert (answer.constraints if isinstance(answer, Equal) else answer.shown()) == witness
