"""
The three-valued verdicts and the comparisons of distributions (#572, ``docs/source/design-measure.md`` §4.8, §4.9,
§5.1): the classes ``Proven``, ``Refuted`` and ``Undecided`` without a truth value, the verdicts of ``<=``, ``<``,
``>=`` and ``>``, the structural ``==`` with its hash; the names of before v0.7.0 were removed without a deprecation
period.
"""
import heapq
import importlib
from typing import assert_never

import pytest

from prodigy.distribution import Difference, NegativeCoefficient, Proven, Refuted, Undecided, Verdict
from prodigy.analysis.config import ForwardAnalysisConfig
from prodigy.distribution.gf.sympy.engine import SympyGF
from prodigy.distribution.printing import print_result
from prodigy.language.ppy_parser import parse_ppy_expr
from tests.distribution.engines import engine_factory


VERDICTS = [Proven("a proof"), Refuted("a refutation", "a witness"), Undecided("no rule decides it")]


def _name(verdict: Verdict[str]) -> str:
    match verdict:
        case Proven(reason=reason):
            return f"proven: {reason}"
        case Refuted(witness=witness):
            return f"refuted by {witness}"
        case Undecided(reason=reason):
            return f"undecided: {reason}"
        case _:
            assert_never(verdict)


def test_pattern_matching_on_all_three_classes():
    assert [_name(verdict) for verdict in VERDICTS] == ["proven: a proof", "refuted by a witness",
                                                         "undecided: no rule decides it"]


@pytest.mark.parametrize("verdict", VERDICTS)
def test_a_verdict_has_no_truth_value(verdict):
    with pytest.raises(TypeError, match=r"\.proven, \.refuted, \.undecided or match"):
        if verdict:
            pass
    with pytest.raises(TypeError):
        _ = not verdict
    with pytest.raises(TypeError):
        _ = verdict and True


@pytest.mark.parametrize("verdict, flags", zip(VERDICTS, [(True, False, False), (False, True, False),
                                                          (False, False, True)]))
def test_properties(verdict, flags):
    assert (verdict.proven, verdict.refuted, verdict.undecided) == flags


@pytest.mark.parametrize("verdict", VERDICTS)
def test_value_is_gone(verdict):
    assert not hasattr(verdict, "value")


def test_the_class_methods_are_gone():
    # decision 20: `proven` is an attribute of every verdict now, so the old class methods cannot stay
    for name in ("proven", "refuted", "undecided"):
        with pytest.raises(AttributeError):
            getattr(Verdict, name)
        with pytest.raises(AttributeError):
            getattr(Verdict[str], name)


def test_a_refutation_needs_a_witness():
    with pytest.raises(ValueError, match="a refutation needs a witness"):
        Refuted("no witness", None)


def test_because_and_with_reason_keep_the_class_and_the_witness():
    assert Undecided("no witness").because("Try another input.") == Undecided("no witness Try another input.")
    assert Refuted("a", 3).with_reason("b") == Refuted("b", 3)
    assert Proven("a").because("b") == Proven("a b")


# --- comparisons of distributions, on every engine (fixture ``factory``) ---------------------------------------

def test_order_returns_verdicts(factory):
    a, b = factory.from_expr("1/(2-x)", "x"), factory.from_expr("1/(2-x) + 1/2", "x")
    assert isinstance(a <= b, Proven) and isinstance(b >= a, Proven)
    assert isinstance(a < b, Proven) and isinstance(b > a, Proven)
    match b <= a:
        case Refuted(witness=NegativeCoefficient(state=state)):
            assert state == {"x": 0}
        case other:
            pytest.fail(f"not refuted with a state: {other}")
    assert (b < a).refuted and (a > b).refuted
    # equality refutes < with the proof of equality as the witness
    strict = a < factory.from_expr("1/(2-x)", "x")
    assert isinstance(strict, Refuted) and isinstance(strict.witness, Proven)
    undecided = factory.from_expr("p*x", "x") <= factory.from_expr("(1-p)*x", "x")
    assert isinstance(undecided, Undecided)


def test_sorting_distributions_raises(factory):
    distributions = [factory.from_expr(text, "x") for text in ("x", "x/2", "x/3")]
    with pytest.raises(TypeError, match="three-valued"):
        sorted(distributions)
    with pytest.raises(TypeError, match="three-valued"):
        min(distributions)
    with pytest.raises(TypeError, match="three-valued"):
        max(distributions)
    with pytest.raises(TypeError, match="three-valued"):
        heapq.heapify(distributions)


def test_equality_is_structural_and_hashable(factory):
    first, second = factory.from_expr("(1 + x)/2", "x"), factory.from_expr("(1 + x)/2", "x")
    assert first == second and hash(first) == hash(second)
    assert len({first, second}) == 1 and second in {first: 1}
    assert first != "(1 + x)/2" and first != 1  # never raises, never parses
    assert first != factory.from_expr("(1 + x)/2", "x", "y")
    # two forms of one function: not ==, but proven equal by is_equal
    other_form = factory.from_expr("1/(1-x) - x/(1-x)", "x")
    one = factory.from_expr("1", "x")
    assert other_form.is_equal(one).proven
    # SymPy keeps the unsimplified form: structurally different (GiNaC normalises when it reads the text)
    if isinstance(one, SympyGF):
        assert other_form != one


def test_is_equal_refutes_with_a_difference(factory):
    verdict = factory.from_expr("x/2", "x").is_equal(factory.from_expr("x/3", "x"))
    assert isinstance(verdict, Refuted) and isinstance(verdict.witness, Difference)
    assert isinstance(factory.from_expr("x", "x").is_equal(object()), Undecided)


def test_is_zero(factory):
    assert factory.from_expr("0", "x").is_zero().proven
    assert factory.from_expr("x - x", "x").is_zero().proven
    assert factory.from_expr("x", "x").is_zero().undecided  # it never refutes: no search for a state


def test_has_mass_at_most(factory):
    """|self| <= |other| on the masses, not the coefficients: x/2 has less mass than 3/4, though not below it."""
    half, three_quarters = factory.from_expr("x/2", "x"), factory.from_expr("3/4", "x")
    assert half.has_mass_at_most(three_quarters).proven
    assert three_quarters.has_mass_at_most(half).refuted
    assert half.has_mass_at_most(half).proven
    assert factory.from_expr("1/(1-x)", "x").has_mass_at_most(half).undecided  # infinite mass


def test_has_finite_mass_and_convergence(factory):
    assert factory.from_expr("(x + 1/2)/(1 - x/2)", "x").has_finite_mass().proven
    assert factory.from_expr("1/(1-x)", "x").has_finite_mass().refuted
    assert factory.from_expr("1/(1-x)", "x").converges_on_unit_polydisc().proven
    assert factory.from_expr("1/(1-2*x)", "x").converges_on_unit_polydisc().refuted


def test_substitute_parameters(factory):
    function = factory.from_expr("(x + a)/(1 - b*x)", "x")
    substituted = function.substitute_parameters({"a": parse_ppy_expr("1/2"), "b": parse_ppy_expr("c / 2")})
    assert substituted.get_parameters() == {"c"}
    assert substituted.is_equal(factory.from_expr("(x + 1/2)/(1 - c*x/2)", "x")).proven
    with pytest.raises(NotImplementedError, match="simultaneous"):
        function.substitute_parameters({"a": parse_ppy_expr("b"), "b": parse_ppy_expr("1")})


def _printed(proposals):
    return [{name: print_result(value).text for name, value in proposal.items()} for proposal in proposals]


def test_parameter_proposals(factory):
    """Proposals in the parameters only, not all zero; none without parameters."""
    template, target = factory.from_expr("a*x + b", "x"), factory.from_expr("x/2 + 1/3", "x")
    assert factory.from_expr("x", "x").parameter_proposals(factory.from_expr("x", "x")) == []
    assert _printed(template.parameter_proposals(target)) == [{"a": "1/2", "b": "1/3"}]
    assert template.parameter_proposals(factory.from_expr("0", "x")) == []  # a = b = 0 only


def test_parameter_proposals_of_an_underdetermined_system(factory):
    """``(a + b)*x`` equals ``x/2`` for every ``b`` with ``a = 1/2 - b``: the free unknown stays a parameter of the
    proposal."""
    template = factory.from_expr("(a + b)*x", "x")
    proposals = _printed(template.parameter_proposals(factory.from_expr("x/2", "x")))
    assert len(proposals) == 1 and len(proposals[0]) == 1
    name, value = next(iter(proposals[0].items()))
    substituted = template.substitute_parameters({name: parse_ppy_expr(value)})
    assert substituted.is_equal(factory.from_expr("x/2", "x")).proven


def test_parameter_proposals_of_a_contradictory_system(factory):
    """``a*x + (1 - 2*a)*y`` is never ``0``: ``a = 0`` and ``a = 1/2`` at once; no proposal."""
    template = factory.from_expr("a*x + (1 - 2*a)*y", "x", "y")
    assert template.parameter_proposals(factory.from_expr("0", "x", "y")) == []


def test_ginac_refuses_a_nonlinear_system():
    """GiNaC solves systems linear in the parameters only; a nonlinear one is "not implemented" with the reason."""
    factory = engine_factory(ForwardAnalysisConfig.Engine.GINAC)
    template = factory.from_expr("a**2*x", "x")
    with pytest.raises(NotImplementedError, match="not linear.*prodigy-ginac-bindings#44"):
        template.parameter_proposals(factory.from_expr("x/4", "x"))


# --- the names of before v0.7.0 are gone ----------------------------------------------------------------------

@pytest.mark.parametrize("old", ["decide_equal", "decide_le_verdict", "decide_le", "decide_lt", "decide_nonneg",
                                 "decide_finite_mass", "is_zero_dist", "is_provably_zero", "is_finite"])
def test_old_names_are_gone(factory, old):
    assert not hasattr(factory.from_expr("x/2", "x"), old)


@pytest.mark.parametrize("module, old", [
    ("prodigy.distribution", "MassVerdict"), ("prodigy.distribution.values", "MassVerdict"),
    ("prodigy.distribution.gf.rules.obligations", "ClosedForm"),
    ("prodigy.distribution.gf.rules.obligations", "MassVerdict"),
    ("prodigy.analysis.values", "sym"), ("prodigy.analysis.loops.common", "InvariantLike"),
    ("prodigy.analysis.loops.rules.common", "InvariantLike"), ("prodigy.analysis.loops.rules.common", "as_exact"),
    ("prodigy.analysis.loops.rules.common", "finite_mass_verdict"),
    ("prodigy.analysis.loops.rules.lower_bound_by_iteration", "_mass"),
    ("prodigy.analysis.loops.common", "_mass"),
    ("prodigy.analysis.loops.rules.lower_bound_by_finite_subinvariant", "exact_mass"),
    ("prodigy.analysis.loops.rules.lower_bound_by_finite_subinvariant", "decide_nonneg"),
    ("prodigy.analysis.loops.rules.lower_bound_by_finite_subinvariant", "_mass"),
])
def test_removed_names_of_the_rules_interface_are_gone(module, old):
    """Removed in v0.7.0 (#572, rules through the interface) without aliases."""
    assert not hasattr(importlib.import_module(module), old)
