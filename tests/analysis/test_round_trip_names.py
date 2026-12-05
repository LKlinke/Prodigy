"""Variables named like constants or builtins (`pi`, `I`, `pow`) are not misread by the solvers and engine
fallbacks (#344): they were read back from strings by `sympy.S`."""
import pytest
import sympy

from prodigy.analysis.solver.sympy_solver import SympySolver
from prodigy.distribution.gf.sympy.engine import SympyGF

NAMES = ["pi", "I", "pow", "E"]


@pytest.mark.parametrize("name", NAMES)
def test_sympy_solver_keeps_variable_names(name):
    f = SympyGF(f"p * {name}", name)
    g = SympyGF(f"(1/2) * {name}", name)
    ok, solutions = SympySolver().solve(f, g)
    assert ok is True
    assert solutions == [{sympy.Symbol("p"): sympy.Rational(1, 2)}]

