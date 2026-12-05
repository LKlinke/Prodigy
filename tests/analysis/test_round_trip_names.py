"""Variables named like constants or builtins (`pi`, `I`, `pow`) are not misread by the solvers and engine
fallbacks (#344): they were read back from strings by `sympy.S`."""
import pytest
import sympy

from prodigy.analysis.solver.sympy_solver import SympySolver
from prodigy.distribution.pgf.sympy.engine import SympyPGF

NAMES = ["pi", "I", "pow", "E"]


@pytest.mark.parametrize("name", NAMES)
def test_sympy_solver_keeps_variable_names(name):
    f = SympyPGF(f"p * {name}", name)
    g = SympyPGF(f"(1/2) * {name}", name)
    ok, solutions = SympySolver().solve(f, g)
    assert ok is True
    assert solutions == [{sympy.Symbol("p"): sympy.Rational(1, 2)}]

