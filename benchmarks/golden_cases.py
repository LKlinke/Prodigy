"""
The cases of the golden comparison (``benchmarks/golden.py``, ``docs/source/examples.md``).

The list is computed once, in the working tree, and written to ``cases.json``: every case carries its program text and
its parameters, so both sides of the comparison run exactly the same input and only the code under ``prodigy/``
differs. A case is a JSON object with ``set``, ``name``, ``engine`` (``SYMPY`` or ``GINAC``), ``kind`` (what
``golden_runner.py`` does with it) and ``limit`` (the hard limit of its process in seconds).

The sets (the comparison of #557 and #558):

- ``auto``, ``rational_function_enumeration``, ``linear_program_search``, ``iterate_threshold`` (``iterate`` with a
  probability threshold), ``explore_occupation_times``: every program of the catalog with ``golden = true`` (a loop)
  under one decision for all loops, the steps recorded and ``Pr[true]`` watched (``evt_synthesis``,
  ``evt_sandwich``, ``mass_threshold`` and ``evt_iterate`` before v0.7.0, #572;
  ``benchmarks/renames/572-pr5-cases.json`` pairs them for ``--ref-cases``);
- ``cases``: the strategies with a user candidate (``check_occupation_invariant``,
  ``check_finite_occupation_subinvariant``) with right and wrong candidates, ``iterate`` and the exploration mode on a
  small program, and the setup the GUI suggests for every library example;
- ``compare``: the library pairs of ``tests/analysis/equivalence/test_compare.py`` through ``compare``;
- ``leq``: the ``<=`` corpus (pairs of generating functions) and ``upper_bound_by_superinvariant`` on the geometric
  loop for several candidates;
- ``ai``: the two language-model strategies with a fake provider, the scenarios of
  ``tests/analysis/test_ai_candidates.py``;
- ``bench``: the benchmark set (:data:`BENCH`, the former ``benchmarks/suite.json``): iterated loops, loop-free
  programs, invariant checks and the coefficient tables of #348, whose times the report compares too.

A case may carry ``coefficients`` (the coefficients per marginal in the result, default 30, as in the GUI),
``steps`` and ``watches`` (default: the steps recorded, ``Pr[true]`` watched) and ``files`` (files it reads by
absolute path, e.g. an invariant in a decision: the cache key covers their content).
"""
from __future__ import annotations

import functools
import re
import sys
from fractions import Fraction
from pathlib import Path
from typing import TYPE_CHECKING, Callable, Dict, List, Optional, Tuple, Union

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

if TYPE_CHECKING:
    from prodigy.examples import Catalog

Case = Dict[str, object]
Decision = Union[str, Dict[str, object]]

ENGINES = ("SYMPY", "GINAC")
LOOP_DECISIONS = {
    "auto": "auto",
    "rational_function_enumeration": "rational_function_enumeration:time_limit=8",
    "linear_program_search": "linear_program_search",
    "iterate_threshold": "iterate:threshold=0.9,iterations=40",
    "explore_occupation_times": "explore_occupation_times:iterations=12",
}
"""The decisions of the loop sets, for every loop of a program."""
SETS = tuple(LOOP_DECISIONS) + ("cases", "compare", "leq", "ai", "bench")
QUICK = ("cases", "compare")
"""``--sets quick``: the suggestions and the pairs, about two minutes on one engine."""
CI_CASES: Dict[str, Tuple[str, ...]] = {
    "auto": (
        "brp", "dueling_cowboys_concrete", "endless_conditioning", "faulty_decrement", "gamblers_ruin",
        "random_walk_steps",
    ),
    "rational_function_enumeration": (
        "coin_until_tails", "geometric_observe", "nested_while", "polya_urn", "thirds_geometric",
        "trivial_iid_observe",
    ),
    "linear_program_search": (
        "coin_until_tails", "dueling_cowboys_p", "galton_watson_critical", "noisy_geometric", "sequential_loops",
        "thirds_geometric",
    ),
    "iterate_threshold": (
        "coin_until_tails", "fast_dice_roller", "hark_counterexample", "random_walk", "rw_counter_observe",
        "trivial_iid",
    ),
    "explore_occupation_times": (
        "fast_dice_roller", "geometric_observe", "ky_die", "negative_binomial_reversed", "random_walk_counter",
        "yule_simon_urn",
    ),
    "cases": (
        "biased", "sug_coin_until_tails__invariant_synthesis", "sug_function__inference",
        "sug_geometric_counter__inference", "sug_geometric_shifted__equivalence", "sug_max__inference",
        "sug_nontermination__inference", "sug_private_information_retrieval__independence",
        "sug_rejection_sampling__equivalence", "sug_telephone_operator__inference", "sug_twocoins__inference",
        "sug_uniform_sampling_loop__inference",
    ),
    "compare": (
        "geometric/equivalence", "geometric_observe_p/parameter_synthesis", "ky_die/equivalence",
        "random_walk_steps/equivalence", "rejection_sampling/equivalence", "uniform_sampling/equivalence",
    ),
    "leq": ("class_sqrt", "diff_geo_neg", "lowest_2", "multi_2", "par_3", "par_6", "superinvariant_2_7_3_3o2",
            "sum_vars_rev"),
    "ai": ("exact", "inv", "none"),
    "bench": (
        "compound_poisson_binomial_coeffs", "dnd_handicap", "dnd_handicap_coeffs", "galton_watson_critical",
        "galton_watson_critical_coeffs", "geometric_synthesis", "ky_die_invariant", "log_series_coins", "monty_hall",
        "nested_while_invariant", "piranha", "poisson_from_coins_coeffs", "polya_urn_coins", "random_walk_invariant",
        "st_petersburg",
    ),
}
"""``--sets ci``, the golden job of every pull request: on both engines, a fixed draw of fast cases from every set
(``golden.py select-ci`` over the ``seconds.jsonl`` of full runs, ``docs/source/examples.md``). Renamed or removed
cases are left out; run ``select-ci`` again when the catalog changed much. The set ``bench`` is taken whole."""

LOOP_LIMIT = 60.0
CASE_LIMIT = 90.0
COMPARE_LIMIT = 120.0
LEQ_LIMIT = 60.0
AI_LIMIT = 120.0
BENCH_LIMIT = 60.0


def _analyse(source: str, decisions: Dict[str, Decision], input_distribution: Optional[str] = None,
             limit: float = CASE_LIMIT, expect: Optional[Dict[str, str]] = None, use: Optional[str] = None) -> Case:
    case: Case = {"kind": "analyse", "source": source, "decisions": decisions, "input": input_distribution,
                  "limit": limit}
    if use is not None:
        case["use"] = use
    if expect:
        case["expect"] = expect
    return case


def loop_cases(decision: str) -> Dict[str, Case]:
    """Every golden program of the catalog under ``decision``."""
    from prodigy.examples import Catalog  # pylint: disable=import-outside-toplevel
    catalog = Catalog.load(ROOT / "pgfexamples")
    return {program.id: _analyse(program.source(), {"*": decision}, limit=LOOP_LIMIT)
            for program in sorted(catalog.programs, key=lambda p: p.id) if program.golden}


def candidate_cases() -> Dict[str, Case]:
    """The user-candidate and iteration cases of #557, and the GUI's suggestion for every library example (the
    loop-free ones too: their outcome is the ``expect`` of the use)."""
    # pylint: disable=import-outside-toplevel
    from prodigy.web.examples import ExampleLibrary
    from tests.analysis import test_occupation_series_identity as series
    from tests.examples.catalog import ROOT as EXAMPLES, example_source
    from tests.programs import BIASED_WALK, GEOMETRIC_LOOP, with_queries

    geometric = with_queries(GEOMETRIC_LOOP, "Ex[c]", "Pr[c == 2]")
    lossy = example_source("lossy_retransmission")
    quadrant = example_source("quadrant_timeout")

    def inv(candidate: str) -> Dict[str, Decision]:
        return {"*": {"strategy": "check_occupation_invariant", "params": {"invariant": candidate}}}

    def sub(candidate: str) -> Dict[str, Decision]:
        return {"*": {"strategy": "check_finite_occupation_subinvariant", "params": {"subinvariant": candidate}}}

    def plain(decision: str) -> Dict[str, Decision]:
        return {"*": decision}

    table: Dict[str, Tuple[str, Dict[str, Decision]]] = {
        "g_inv_exact": (geometric, inv("(x + 1/2)/(1 - c/2)")),
        "g_inv_wrong": (geometric, inv("(x + 1/3)/(1 - c/2)")),
        "g_inv_param": (geometric, inv("(x + a)/(1 - c/2)")),
        "g_inv_near": (geometric, inv("(x + 1/2)/(1 - 50000000000000000001/100000000000000000000*c)")),
        "g_sub_exact": (geometric, sub("(x + 1/2)/(1 - c/2)")),
        "g_sub_half": (geometric, sub("(x + 1/2)/(1 - c/2)/2")),
        "g_sub_double": (geometric, sub("2*(x + 1/2)/(1 - c/2)")),
        "g_sub_negative": (geometric, sub("(x - 1/2)/(1 - c/2)")),
        "g_sub_infinite": (geometric, sub("x/(1 - c)")),
        "g_iterate": (geometric, plain("iterate:iterations=6")),
        "g_threshold": (geometric, plain("iterate:threshold=0.99,iterations=unlimited")),
        "g_threshold_cap": (geometric, plain("iterate:threshold=0.999,iterations=3")),
        "g_explore": (geometric, plain("explore_occupation_times:iterations=7")),
        "lossy_sub": (lossy, sub("(1 + d/3) / (1 - 3/5*c)")),
        "lossy_sub_half": (lossy, sub("(1 + d/3) / (1 - 3/5*c) / 2")),
        "lossy_sub_double": (lossy, sub("2 * (1 + d/3) / (1 - 3/5*c)")),
        "quad_sub": (quadrant, sub("x*y/(1-9/50*(x+y))*(1+z/10)")),
        "reset_spurious": (series.RESET_WALK, inv(series.SPURIOUS)),
        "reset_ok": (series.RESET_WALK, inv("5/(2 - x) + t*(1/2 + x^5/2)")),
        "biased": (BIASED_WALK, inv("-1/2 + 3/2/(1 - 2*x)")),
        "formal_divergent_exit": (series.FORMAL_WALK, inv(series.DIVERGENT_EXIT)),
        "formal_2": (series.FORMAL_WALK, inv("(1 + x^2 - 2*x^2)/(1 - x)^2")),
        "diverging": (series.DIVERGING, inv("1/(1 - c)")),
    }
    cases = {name: _analyse(source, decisions) for name, (source, decisions) in table.items()}
    library = ExampleLibrary(EXAMPLES)
    catalog = library.catalog
    for example in library.examples:
        data = library.load(example.id)
        suggestion = data["suggestion"]
        use = catalog.use(example.id) if catalog is not None and not catalog.legacy else None
        expect = dict(use.expect) if use is not None else None
        cases["sug_" + example.id.replace("/", "__")] = _analyse(
            data["source"], suggestion["decisions"], suggestion["input_distribution"], expect=expect, use=example.id)
    return cases


def compare_cases() -> Dict[str, Case]:
    """The library pairs of ``test_compare.py`` (loop-free pairs and the loopy ones with their invariants)."""
    from tests.analysis.equivalence import test_compare  # pylint: disable=import-outside-toplevel
    cases: Dict[str, Case] = {}
    for param in test_compare._library_pairs():  # pylint: disable=protected-access
        path, counterpart, invariants, _ = param.values
        cases[str(param.id)] = {"kind": "compare", "first": Path(path).read_text(encoding="utf-8"),
                                "second": Path(counterpart).read_text(encoding="utf-8"),
                                "invariants": [str(Path(i).resolve()) for i in invariants], "limit": COMPARE_LIMIT}
    return cases


LEQ_PAIRS: Dict[str, Tuple[str, str, str, str]] = {
    # name: (lhs, rhs, variables, parameters)
    "441_a_b": ("1/(2-x) + 1/2", "1/(2-x)", "x", ""), "441_b_a": ("1/(2-x)", "1/(2-x) + 1/2", "x", ""),
    "equal_inf": ("1/(2-x)", "1/(2-x)", "x", ""), "equal_forms": ("1/(2-x)", "(1/2)/(1-x/2)", "x", ""),
    "fin_half": ("x^2*y^3/2", "x^2*y^3", "x y", ""), "fin_double": ("x^2*y^3", "x^2*y^3/2", "x y", ""),
    "fin_same": ("x*y/2 + y/2", "x*y/2 + y/2", "x y", ""), "fin_xy": ("x/2", "y/2", "x y", ""),
    "fin_mix": ("1/2*x^2*y^3 + 1/2*x^3*y^2", "1/3*x^2*y^3 + 2/3*x^3*y^2", "x y", ""),
    "finite_below_inf": ("x/4", "1/(2-x)", "x", ""), "finite_not_below": ("x", "1/(2-x)", "x", ""),
    "inf_below_fin": ("1/(2-x)", "x/4", "x", ""), "construction": ("1/(2-x)", "1/(2-x) + 1/(3-x)", "x", ""),
    "x30": ("1/(2-x)", "1/(2-x) - x^30", "x", ""), "walk_geom": ("(1-sqrt(1-x^2))/x", "2/(2-x)-1", "x", ""),
    "multi_1": ("x*y/4", "1/((2-x)*(2-y))", "x y", ""), "multi_2": ("x*y/16", "1/((2-x)*(2-y))", "x y", ""),
    "par_1": ("p*x", "x", "x", "p"), "par_2": ("x/4", "p/(2-x)", "x", "p"), "par_3": ("p*x", "1/(2-x)", "x", "p"),
    "par_4": ("p*x", "p*x + 1/2", "x", "p"), "par_5": ("p*x + 1", "p*x + 1/2", "x", "p"),
    "par_6": ("p*x", "(1-p)*x", "x", "p"), "par_7": ("p*x", "p*x + x/2", "x", "p"),
    "exp2": ("1/(2-x)", "1/(2-x) + exp(x^2) - 1 - x^2", "x", ""),
    "exp1": ("1/(2-x)", "1/(2-x) + exp(x) - 1 - x", "x", ""),
    "sqrt": ("1/(2-x)", "1/(2-x) + 1 - sqrt(1-x)", "x", ""),
    "class_sqrt": ("(1 - (1 - x^2)^(1/2)) / x / 2", "(1 - (1 - x^2)^(1/2)) / x", "x", ""),
    "class_quad": ("1/(x^2 + 8*x - 16) * (-1)", "2/(16 - 8*x - x^2) + x/(16 - 8*x - x^2)", "x", ""),
    "poisson": ("exp(x - 1)/2", "exp(x - 1)", "x", ""), "poisson_rev": ("exp(x - 1)", "exp(x - 1)/2", "x", ""),
    "diff_geo": ("1/(1-x/2)", "1/(1-x/2) + x^3*(1/(1-x/3) - 1/(1-x/4))", "x", ""),
    "diff_geo_neg": ("1/(1-x/2) + x^3*(1/(1-x/3) - 1/(1-x/4))", "1/(1-x/2)", "x", ""),
    "shift": ("x/(2-x)", "1/(2-x)", "x", ""), "shift_rev": ("1/(2-x)", "x/(2-x)", "x", ""),
    "prod": ("1/((3-x)*(3-y))", "1/((2-x)*(2-y))", "x y", ""),
    "prod_rev": ("1/((2-x)*(2-y))", "1/((3-x)*(3-y))", "x y", ""),
    "sum_vars": ("1/(4-x-y)", "1/(2-x-y)", "x y", ""), "sum_vars_rev": ("1/(2-x-y)", "1/(4-x-y)", "x y", ""),
    "log": ("-log(1-x/2)", "-log(1-x/2) + x/3", "x", ""), "log_rev": ("-log(1-x/2)", "x", "x", ""),
}
"""The ``<=`` corpus of #558: pairs on both sides of every rule of the decider, with and without parameters."""
for _i, (_c, _q, _d) in enumerate([("1/3", "1/2", "1/5"), ("1/3", "1/2", "-1/5"), ("2/5", "1/3", "1/7"),
                                   ("2/5", "1/3", "-1/7"), ("1/2", "1/4", "-1/2")]):
    LEQ_PAIRS[f"lowest_{_i}"] = (f"({_c})*(1+({_q})*x)*(1+({_q})^2*x^2)/(1-({_q})^4*x^4) + y/(2-y)",
                                 f"({_c}+({_d}))/(1-({_q})*x) + y/(2-y)", "x y", "")


def leq_cases() -> Dict[str, Case]:
    """The ``<=`` corpus and ``upper_bound_by_superinvariant`` on the loop ``{x = 0} [p] {c = c + k}`` with ``f``
    times its invariant."""
    cases: Dict[str, Case] = {name: {"kind": "leq", "lhs": lhs, "rhs": rhs, "variables": variables.split(),
                                     "parameters": parameters.split(), "limit": LEQ_LIMIT}
                              for name, (lhs, rhs, variables, parameters) in LEQ_PAIRS.items()}
    for p, k in [(Fraction(1, 2), 1), (Fraction(1, 3), 2), (Fraction(3, 5), 1), (Fraction(2, 7), 3)]:
        for factor in ("1", "2", "1/2", "3/2", "99/100", "101/100"):
            name = f"superinvariant_{p.numerator}_{p.denominator}_{k}_{factor.replace('/', 'o')}"
            cases[name] = {"kind": "superinvariant", "p": str(p), "k": k, "factor": factor, "limit": LEQ_LIMIT}
    return cases


AI_PROGRAM = """x: nat;
c: nat;
x = 1;
while (x == 1) {
    {
        x = 0;
    } [1/2] {
        c = c + 1;
    }
}
query Ex[c];
"""
AI_SCENARIOS: Dict[str, Tuple[str, int, List[Union[str, Dict[str, str]]]]] = {
    # name: (form, attempts, answers of the fake model; {"error": …} raises AIRequestError); the form is the strategy
    # that checks the candidate (ai_candidates.FORMS)
    "inv": ("check_occupation_invariant", 3, ["I = x/(1 - c/2)", "Here it is:\n```\n(x + 1/2)/(1 - c/2)\n```"]),
    "none": ("check_occupation_invariant", 2, ["__import__('os').system('true')", "x"]),
    "sub1": ("check_finite_occupation_subinvariant", 1, ["(x + 1/2)/(1 - c/2)/2"]),
    "sub5": ("check_finite_occupation_subinvariant", 5, ["(x + 1/2)/(1 - c/2)/2", "x + 2*c", "(x + 1/2)/(1 - c/2)/4",
                                                         "(x + 1/2)/(1 - c/2)/(4/3)", "(x + 1/2)/(1 - c/2)/3"]),
    "exact": ("check_finite_occupation_subinvariant", 3, ["(x + 1/2)/(1 - c/2)/2", "(x + 1/2)/(1 - c/2)", "x"]),
    "fail": ("check_finite_occupation_subinvariant", 3, ["(x + 1/2)/(1 - c/2)/2", {"error": "rate limited"}]),
    "empty": ("check_occupation_invariant", 2, ["", "(x + 1/2)/(1 - c/2)"]),
}


def ai_cases() -> Dict[str, Case]:
    return {name: {"kind": "ai", "source": AI_PROGRAM, "form": form, "attempts": attempts, "answers": answers,
                   "limit": AI_LIMIT}
            for name, (form, attempts, answers) in AI_SCENARIOS.items()}


BENCH: Dict[str, Tuple[str, Dict[str, str], int]] = {
    # name: (program id, loop decisions (@USE#N: the file of the N-th invariant of the use USE), coefficients)
    "st_petersburg": ("st_petersburg", {"0": "iterate:iterations=30"}, 0),  # sparse polynomials of degree 2^k (#224)
    "galton_watson_critical": ("galton_watson_critical", {"0": "iterate:iterations=15"}, 0),  # geometric in a loop
    "polya_urn_coins": ("polya_urn_coins", {"0": "iterate:iterations=3", "1": "iterate:iterations=10"}, 0),  # nested
    "log_series_coins": ("log_series_coins", {"0": "iterate:iterations=15"}, 0),  # observe after a loop (#224)
    "dnd_handicap": ("dnd_handicap", {}, 0),  # loop-free
    "monty_hall": ("monty_hall", {}, 0),
    "piranha": ("piranha", {}, 0),
    "nested_while_invariant": ("nested_while",
                               {"0": "check_program_equivalence:invariant_file=@nested_while/equivalence#0",
                                "1": "check_program_equivalence:invariant_file=@nested_while/equivalence#1"}, 0),
    "random_walk_invariant": ("random_walk_steps",
                              {"0": "check_program_equivalence:invariant_file=@random_walk_steps/equivalence#0"}, 0),
    "geometric_synthesis": ("coin_until_tails", {"0": "rational_function_enumeration"}, 0),
    "ky_die_invariant": ("ky_die", {"0": "check_program_equivalence:invariant_file=@ky_die/equivalence#0"}, 0),
    # 100 coefficients of an algebraic result, of a multivariate loop-free one and of an iterated nested loop with
    # conditioning (#348); the GUI's 30 coefficients of exp of a polynomial, by the recurrence of F' = g'F (#455)
    "galton_watson_critical_coeffs": ("galton_watson_critical", {"0": "iterate:iterations=15"}, 100),
    "dnd_handicap_coeffs": ("dnd_handicap", {}, 100),
    "poisson_from_coins_coeffs": ("poisson_from_coins", {"0": "iterate:iterations=5", "1": "iterate:iterations=10"},
                                  100),
    "compound_poisson_binomial_coeffs": ("compound_poisson_binomial", {}, 30),
}
"""The benchmark set (``make bench`` before it merged into the golden comparison; the uses of these programs list the
suite ``bench`` in the catalog). The times of its cases are the ones the CI watches in every pull request."""


_INVARIANT = re.compile(r"@([^#\s]+)#(\d+)")


def _with_invariants(catalog: "Catalog", spec: str) -> Tuple[str, List[str]]:
    """``spec`` with every ``@USE#N`` replaced by the absolute path of the N-th invariant of the use ``USE``, and
    those paths."""
    files = [str(Path(catalog.use(use).invariants[int(number)]).resolve()) for use, number in _INVARIANT.findall(spec)]
    parts = iter(files)
    return _INVARIANT.sub(lambda _: next(parts), spec), files


def bench_cases() -> Dict[str, Case]:
    """:data:`BENCH` with the program texts and the invariant files by absolute path."""
    from prodigy.examples import Catalog  # pylint: disable=import-outside-toplevel
    catalog = Catalog.load(ROOT / "pgfexamples")
    cases: Dict[str, Case] = {}
    for name, entry in BENCH.items():
        program, loops, coefficients = entry
        decisions: Dict[str, Decision] = {}
        files: List[str] = []
        for loop in sorted(loops):
            decisions[loop], found = _with_invariants(catalog, loops[loop])
            files += found
        case = _analyse(catalog.program(program).source(), decisions, limit=BENCH_LIMIT)
        # as ``prodigy analyze --json`` runs it: no steps recorded, nothing watched (recording the steps of an
        # iterated loop costs far more than the analysis itself, e.g. 30 s against 0.3 s for st_petersburg)
        case.update(coefficients=coefficients, steps=False, watches=[])
        if files:
            case["files"] = files
        cases[name] = case
    return cases


PROVIDERS: Dict[str, Callable[[], Dict[str, Case]]] = {
    **{name: functools.partial(loop_cases, decision) for name, decision in LOOP_DECISIONS.items()},
    "cases": candidate_cases, "compare": compare_cases, "leq": leq_cases, "ai": ai_cases, "bench": bench_cases,
}


def build(sets: List[str], engines: List[str]) -> List[Case]:
    """The cases of ``sets`` on ``engines``, in a fixed order."""
    out: List[Case] = []
    for name in sets:
        provided = PROVIDERS[name]()
        for engine in engines:
            for case_name, case in provided.items():
                out.append({"set": name, "name": case_name, "engine": engine, **case})
    return out
