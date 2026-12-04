"""
The three-valued verdicts and the comparisons of distributions (#572, ``docs/source/design-measure.md`` §4.8, §4.9,
§5.1): the classes ``Proven``, ``Refuted`` and ``Undecided`` without a truth value, the verdicts of ``<=``, ``<``,
``>=`` and ``>``, the structural ``==`` with its hash, and the deprecated names of before v0.7.0, which give the
same values with a ``DeprecationWarning``.
"""
import heapq
from typing import assert_never

import pytest

from prodigy.distribution import Difference, NegativeCoefficient, Proven, Refuted, Undecided, Verdict
from prodigy.distribution.pgf.sympy.engine import SympyPGF
from prodigy.distribution.values import MassVerdict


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


@pytest.mark.parametrize("verdict, value", zip(VERDICTS, [True, False, None]))
def test_value_is_deprecated(verdict, value):
    with pytest.warns(DeprecationWarning, match="Verdict.value"):
        assert verdict.value is value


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
    if isinstance(one, SympyPGF):
        assert other_form != one


def test_is_equal_refutes_with_a_difference(factory):
    verdict = factory.from_expr("x/2", "x").is_equal(factory.from_expr("x/3", "x"))
    assert isinstance(verdict, Refuted) and isinstance(verdict.witness, Difference)
    assert isinstance(factory.from_expr("x", "x").is_equal(object()), Undecided)


def test_is_zero(factory):
    assert factory.from_expr("0", "x").is_zero().proven
    assert factory.from_expr("x - x", "x").is_zero().proven
    assert factory.from_expr("x", "x").is_zero().undecided  # it never refutes: no search for a state


# --- the deprecated names give the same value and warn ----------------------------------------------------------

def _value(verdict):
    return True if verdict.proven else False if verdict.refuted else None


DEPRECATED = [
    # old name, arguments, new name, how the new value maps to the old one
    ("decide_equal", ("x/2",), "is_equal", _value),
    ("decide_le_verdict", ("x",), "is_less_or_equal", lambda verdict: verdict),
    ("decide_le", ("x",), "is_less_or_equal", _value),
    ("decide_lt", ("x",), "__lt__", _value),
    ("decide_nonneg", (), "is_non_negative", lambda verdict: verdict),
    ("decide_finite_mass", (), "has_finite_mass", lambda verdict: verdict),
    ("is_zero_dist", (), "is_literally_zero", lambda value: value),
    ("is_provably_zero", (), "is_zero", lambda verdict: verdict.proven),
    ("is_finite", (), "has_finite_support", lambda value: value),
]


@pytest.mark.parametrize("old, arguments, new, convert", DEPRECATED, ids=[row[0] for row in DEPRECATED])
@pytest.mark.parametrize("text", ["x/2", "1/(2-x)", "0", "x - x"])
def test_deprecated_names(factory, old, arguments, new, convert, text):
    dist = factory.from_expr(text, "x")
    operands = [factory.from_expr(argument, "x") for argument in arguments]
    expected = convert(getattr(dist, new)(*operands))
    with pytest.warns(DeprecationWarning, match=rf"Distribution\.{old} is deprecated"):
        value = getattr(dist, old)(*operands)
    if isinstance(expected, MassVerdict):
        assert value.verdict == expected.verdict and str(value.value) == str(expected.value)
    else:
        assert value == expected
